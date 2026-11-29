"""Distill multiple public-view teachers into an action-aware policy and terminal value."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..battle_value import opponent
from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import DRAFT, PREVIEW, ident, make_decision
from ..sim import FORMAT, SEATS, Showdown, fingerprint, play_game
from ..tactics import load_card_profiles
from .pikapro_matches import LearnedCourse, VisibleChannel, action_features, action_vocabulary, agrees, choice_key, load
from .pikapro_parity import WHEEL, choice_text
from .pikapro_selfplay import PolicyValue, masked, shared_actions
from .terminal_replay import development_games


MATCHUPS = (("joint", "forecast-replies"), ("forecast-replies", "forecast-replies"),
            ("forecast", "forecast-replies"), ("joint", "forecast"))
STYLES = ("joint", "forecast", "forecast-replies", "frozen-champion", "archived-rival")


def native_runtime(args):
    wheel = args.source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl"
    if sha256(wheel.read_bytes()).hexdigest() != WHEEL:
        raise ValueError("Expected the attested Windows wheel")
    sys.path.insert(0, str(args.runtime.resolve(strict=True)))
    import pikapro
    from pikapro import rl

    if pikapro.__version__ != "0.2.0" or pikapro.ACTION_SPACE_VERSION != 1:
        raise ValueError("The native course action space changed")
    return pikapro, rl


def compile_choice(pikapro, space, session, request, action):
    text = choice_text(request, action)
    if action["type"] == "select_lineup":
        return space.encode(pikapro.Choice.team([int(slot) - 1 for slot in text[5:]]))
    moves = []
    rows = {mon.species: mon.row for mon in session.view.team.values()} if "switch" in text else {}
    for slot, (kind, *fields) in enumerate(choice_key(text)):
        if kind == "pass":
            moves.append(pikapro.SlotAction("pass"))
        elif kind == "switch":
            name = ident(action[f"slot_{slot}"]["species"])
            moves.append(pikapro.SlotAction("switch", rows[name]))
        else:
            moves.append(pikapro.SlotAction("move", fields[0] - 1, target=fields[1] if len(fields) > 1 else None))
    return space.joint_index([space.encode_slot(move) for move in moves])


class Demonstration:
    needs_proxy_evidence = True
    needs_own_proposals = True

    def __init__(self, pikapro, rl, cards, space, allowed, vocabulary, style, policy=None):
        self.pikapro, self.space, self.allowed = pikapro, space, allowed
        self.vocabulary, self.style, self.policy = vocabulary, STYLES.index(style), policy
        self.channel = VisibleChannel(rl, cards)
        self.rows = []
        self.audit = Counter()

    def record(self, decision, seat, evidence, action):
        request = self.channel.receive(decision, seat, evidence)
        session = self.channel.session
        self.audit["decisions"] += 1
        if not session.needs_action:
            self.audit["unavailable_request"] += 1
            return
        try:
            index = compile_choice(self.pikapro, self.space, session, request, action)
        except (ValueError, StopIteration, KeyError) as error:
            self.audit["unmapped_action"] += 1
            if self.audit["unmapped_action"] == 1:
                self.audit[f"unmapped {str(error)[:55]}"] += 1
            return
        label = int(np.searchsorted(self.allowed, index))
        if label >= len(self.allowed) or self.allowed[label] != index or not session.mask[index]:
            self.audit["unrepresented_action"] += 1
            if self.audit["unrepresented_action"] == 1:
                self.audit[f"unrepresented {choice_text(request, action)}"] += 1
            return
        obs = session.obs.astype(np.float16)
        mask = np.packbits(session.mask[self.allowed])
        observed = choice_key(session.choice([index]))
        expected = choice_key(choice_text(request, action))
        if observed != expected and (decision.phase == PREVIEW or not agrees(observed, expected)):
            self.audit["round_trip_error"] += 1
            if self.audit["round_trip_error"] == 1:
                self.audit[f"roundtrip {observed} <> {expected}"] += 1
            return
        self.rows.append((obs, action_features(self.vocabulary, decision, request).astype(np.int16), mask, label, self.style))
        self.audit["recorded"] += 1
        self.audit[f"style_{STYLES[self.style]}"] += 1
        self.audit["preview"] += int(decision.phase == PREVIEW)

    def choose_with_public_history(self, decision, seat, evidence):
        action = decision.validate(self.policy(decision))
        if decision.phase != DRAFT:
            self.record(decision, seat, evidence, action)
        return action


class OnPolicyDemonstration(Demonstration):
    """The student acts in Showdown. Forecast supplies a label on that same view."""

    def __init__(self, *args, student, **kwargs):
        super().__init__(*args, **kwargs)
        self.student = student

    def choose_with_public_history(self, decision, seat, evidence):
        action = self.student.choose_with_public_history(decision, seat, evidence)
        if decision.phase != DRAFT:
            self.policy.observe(decision)
            label, _ = self.policy.rank(decision)[0]
            self.record(decision, seat, evidence, decision.validate(label))
            self.policy.record(decision, action)
            self.audit["changed_teacher_label"] += action != label
        return action


def replay(engine, cards, game, policies):
    records = iter(game["trace"])
    reply = engine.call("start", format=FORMAT, seed=game["battle_seed"],
                        rosters={seat: [cards[name] for name in game["roster"][seat]] for seat in SEATS},
                        search_seats=list(SEATS), proxy_seats=list(SEATS), proposal_seats=list(SEATS))
    for _ in range(500):
        if reply["ended"]:
            break
        for view in reply["views"]:
            seat = view["seat"]
            decision = make_decision(view["phase"], view["raw"], view["templates"], seat)
            if decision.phase == PREVIEW:
                action = game["lineups"][seat]
            else:
                event = next(records)
                if (event["seat"], event["turn"]) != (seat, decision.observation["turn"]):
                    raise RuntimeError("Archived development trajectory drifted")
                action = event["action"]
            policies[seat].record(decision, seat, view["search"], decision.validate(action))
            reply = engine.call("choose", seat=seat, action=action)
    if not reply["ended"] or reply["winner"] != game["winner"] or next(records, None) is not None:
        raise RuntimeError("Archived development outcome did not replay")
    return reply["winner"]


def shard(args, number, jobs, cards):
    torch.set_num_threads(1)
    pikapro, rl = native_runtime(args)
    space = pikapro.ActionSpace("gen9vgc")
    allowed, vocabulary = shared_actions(space), action_vocabulary(cards)
    by_species = {ident(card["species"]): card for card in cards}
    by_id = {card["card_id"]: card for card in cards}
    profiles = load_card_profiles(cards, with_sets=True)
    if args.roll_in:
        _, [(model, indices, mode, typing)] = load(args, [args.roll_in], cards)
        if not np.array_equal(indices, allowed):
            raise ValueError("Roll-in checkpoint has a different legal action representation")
    data, metrics = [], Counter()
    with Showdown() as engine:
        for root, held, game in jobs:
            if args.roll_in:
                base = MATCHUPS[root % len(MATCHUPS)]
                matches = [(styles, None) for styles in (base, base[::-1])]
            elif game is None:
                base = MATCHUPS[root % len(MATCHUPS)]
                matches = [(styles, None) for styles in dict.fromkeys((base, base[::-1]))]
            else:
                matches = [(tuple("frozen-champion" if seat == game["actor"] else "archived-rival" for seat in SEATS), game)]
            for swap, (styles, archived) in enumerate(matches):
                if args.roll_in:
                    focal, rival = SEATS[swap], SEATS[1 - swap]
                    student = LearnedCourse(rl, model, indices, by_species, profiles, args.device, mode, typing)
                    policies = {focal: OnPolicyDemonstration(pikapro, rl, by_species, space, allowed, vocabulary,
                                "forecast-replies", opponent(profiles, "forecast-replies"), student=student),
                                rival: opponent(profiles, styles[1 - swap])}
                    observers = (focal,)
                else:
                    policies = {seat: Demonstration(pikapro, rl, by_species, space, allowed, vocabulary, style,
                                                    opponent(profiles, style) if archived is None else None)
                                for seat, style in zip(SEATS, styles, strict=True)}
                    observers = SEATS
                if archived is None:
                    clocks = defaultdict(list)
                    winner = play_game(engine, cards, policies, root, clocks)
                    if any(event for rows in clocks.values() for _, _, event in rows):
                        raise RuntimeError("A demonstration exceeded the real match clock")
                else:
                    winner = replay(engine, by_id, archived, policies)
                metrics["games"] += 1
                metrics["archived_games"] += int(archived is not None)
                for seat in observers:
                    policy = policies[seat]
                    target = 0 if winner is None else 1 if winner == seat else -1
                    metrics.update(policy.audit)
                    data.extend((*row, target, int(held)) for row in policy.rows)
    names = ("obs", "features", "mask", "label", "style", "result", "held")
    with (args.output / f"shard-{number:04}.npz").open("xb") as stream:
        np.savez_compressed(stream, **{name: np.asarray(column) for name, column in zip(names, zip(*data), strict=True)})
    return dict(metrics)


def source_lock():
    sources = [Path(__file__), *(Path(__file__).with_name(name) for name in
               ("pikapro_selfplay.py", "pikapro_matches.py", "pikapro_parity.py", "terminal_replay.py")),
               Path("pokemon_agent/showdown.cjs"), Path("pokemon_agent/forecast.py"), Path("pokemon_agent/joint.py"),
               Path("package-lock.json")]
    return {str(path): sha256(path.read_bytes()).hexdigest() for path in sources}


def collect(args):
    cards = read(CATALOG)
    roots = range(args.seed, args.seed + args.train_pools + args.held_pools)
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(pools) or any(
        not used_pools(cards, workspace).isdisjoint(pools.values()) for workspace in (Path("."), *args.prior_workspace)
    ):
        raise ValueError("Use distinct development pools")
    archived, archive_lock, _ = development_games(args.trajectories, cards)
    jobs = [(root, i >= args.train_pools, None) for i, root in enumerate(roots)]
    jobs.extend((int(root), False, game) for _, root, _, _, game in archived)
    files = [args.roll_in, args.roll_in.parent / "config.json"] if args.roll_in else []

    def lock():
        return source_lock() | {str(path): sha256(path.read_bytes()).hexdigest() for path in files}

    locked = lock()
    save(args.output / "registration.json", {"pools": pools, "train_pools": args.train_pools, "held_pools": args.held_pools,
         "stage": "development demonstrations", "archive_sources": archive_lock, "sources": locked, "matchups": MATCHUPS,
         "roll_in": str(args.roll_in) if args.roll_in else None,
         "wheel_sha256": WHEEL, "api_calls": 0, "catalog": fingerprint(cards)})
    start = perf_counter()
    counts = Counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        tasks = {executor.submit(shard, args, batch, jobs[i:i+32], cards): batch for batch, i in enumerate(range(0, len(jobs), 32))}
        for task in as_completed(tasks):
            counts.update(task.result())
            if (tasks[task] + 1) % 5 == 0:
                print(f"Completed shard {tasks[task] + 1}, recorded {counts['recorded']} and {counts['games']} games so far", flush=True)
    if locked != lock():
        raise RuntimeError("A locked input changed during collection")
    if counts["recorded"] < .97 * counts["decisions"]:
        raise RuntimeError(f"The legal replay projection retained too few positions: {dict(counts)}")
    files = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.glob("shard-*.npz"))}
    print(dict(counts), flush=True)
    save(args.output / "completed.json", {"pools": pools, "counts": dict(counts), "sha256": files,
         "wall_seconds": perf_counter() - start, "action_indices": shared_actions(native_runtime(args)[0].ActionSpace("gen9vgc")).tolist()})


def load_data(path):
    manifest = read(path / "completed.json")
    arrays = defaultdict(list)
    for name, expected in manifest["sha256"].items():
        shard_path = path / name
        if expected != sha256(shard_path.read_bytes()).hexdigest():
            raise ValueError(f"Demonstration shard changed: {shard_path}")
        with np.load(shard_path, allow_pickle=False) as shard:
            for field in shard.files:
                arrays[field].append(shard[field])
    data = {name: np.concatenate(parts) for name, parts in arrays.items()}
    data["mask"] = np.unpackbits(data["mask"], axis=-1, count=len(manifest["action_indices"])).astype(bool)
    if not data["mask"][np.arange(len(data["mask"])), data["label"]].all():
        raise ValueError("A teacher action lies outside the legal training mask")
    return manifest, data


@torch.no_grad()
def assess(model, data, subset, size):
    totals = np.zeros(5)
    for selected in subset.split(size):
        values = {name: tensor[selected] for name, tensor in data.items()}
        logits, value = model(values["obs"])
        logits = masked(logits, values["mask"])
        _, top = logits.topk(5)
        which = values["label"][:, None] == top
        totals += [len(selected), int(which[:, 0].sum()), int(which.any(1).sum()),
                   float(F.cross_entropy(logits, values["label"], reduction="sum")),
                   float(F.mse_loss(value.tanh(), values["result"], reduction="sum"))]
    count, top1, top5, nll, value_mse = totals
    return {"count": int(count), "top1": top1 / count, "top5": top5 / count, "nll": nll / count,
            "value_mse": value_mse / count}


def fit(args):
    cards = read(CATALOG)
    vocabulary = action_vocabulary(cards)
    data_manifest, data = load_data(args.data)
    if read(args.data / "registration.json")["catalog"] != fingerprint(cards):
        raise ValueError("The demonstration catalog changed")
    base_size = len(data["held"])
    if args.relabel:
        other_manifest, other = load_data(args.relabel)
        other_lock = read(args.relabel / "registration.json")
        if (other_lock["catalog"] != fingerprint(cards) or data_manifest["action_indices"] != other_manifest["action_indices"]
                or not set(data_manifest["pools"].values()).isdisjoint(other_manifest["pools"].values())):
            raise ValueError("The policy roll-in must use compatible actions and independent pools")
        data = {name: np.concatenate((rows, other[name])) for name, rows in data.items()}
    parent = read(args.parent.parent / "config.json")
    if parent["action_indices"] != data_manifest["action_indices"] or "card_vocab" in parent["network"]:
        raise ValueError("The parent model expects a different observation or menu")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats()
    config = parent["network"] | {"action_vocab": len(vocabulary) + 1}
    model = PolicyValue(**config).to(device)
    keys = model.load_state_dict(torch.load(args.parent, map_location="cpu", weights_only=True), strict=False)
    expected = set() if "action_vocab" in parent["network"] else {"action_tokens.weight", "action_context.weight"}
    if set(keys.missing_keys) != expected or keys.unexpected_keys:
        raise ValueError("An imitation arm did not load the same PPO parent")
    raw = data["obs"].astype(np.float32)
    additions = data["features"] if args.typing == "visible" else np.zeros_like(data["features"])
    tensors = {"obs": torch.as_tensor(np.concatenate((raw, additions), axis=1), device=device),
               "mask": torch.as_tensor(data["mask"], device=device),
               "label": torch.as_tensor(data["label"], dtype=torch.long, device=device),
               "result": torch.as_tensor(data["result"], dtype=torch.float32, device=device)}
    train = torch.as_tensor(np.flatnonzero(data["held"] == 0), device=device)
    held = torch.as_tensor(np.flatnonzero(data["held"][:base_size] == 1), device=device)
    policy_held = torch.as_tensor(np.flatnonzero(data["held"][base_size:] == 1) + base_size, device=device)
    styles = torch.as_tensor(data["style"][data["held"] == 0], dtype=torch.long, device=device)
    weights = torch.tensor([1., 1., 2., 8., 4.], device=device)[styles]
    if args.relabel:
        on_policy = train >= base_size
        weights[on_policy] *= args.relabel_share / weights[on_policy].sum()
        weights[~on_policy] *= (1. - args.relabel_share) / weights[~on_policy].sum()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    save(args.output / "config.json", {"typing": args.typing, "network": config, "action_indices": parent["action_indices"],
         "action_vocabulary_sha256": fingerprint(vocabulary), "seed": args.seed,
         "num_parameters": sum(p.numel() for p in model.parameters()), "parent_sha256": sha256(args.parent.read_bytes()).hexdigest(),
         "data_sha256": sha256((args.data / "completed.json").read_bytes()).hexdigest(), "sources": source_lock(),
         "policy_data_sha256": sha256((args.relabel / "completed.json").read_bytes()).hexdigest() if args.relabel else None,
         "policy_data_probability": args.relabel_share, "learning_rate": args.learning_rate})
    start, points = perf_counter(), []
    for step in range(args.updates + 1):
        if step:
            indices = train[torch.multinomial(weights, args.batch, replacement=True)]
            group = {name: tensor[indices] for name, tensor in tensors.items()}
            logits, value = model(group["obs"])
            loss = F.cross_entropy(masked(logits, group["mask"]), group["label"]) + .15 * F.mse_loss(value.tanh(), group["result"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        if step in (0, args.updates // 2, args.updates):
            report = {"update": step, "seconds": perf_counter() - start, **assess(model, tensors, held, args.batch)}
            if len(policy_held):
                report["policy_distribution"] = assess(model, tensors, policy_held, args.batch)
            points.append(report)
            print(report, flush=True)
            if step:
                torch.save(model.state_dict(), args.output / f"update-{step}.pt")
    save(args.output / "training.json", {"samples": len(train), "held": len(held), "curves": points,
         "elapsed_seconds": perf_counter() - start, "api_cost_usd": 0.,
         "allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    generate = modes.add_parser("collect")
    train = modes.add_parser("fit")
    for mode in (generate, train):
        mode.add_argument("--output", type=Path, required=True)
        mode.add_argument("--seed", type=int, required=True)
    for name in ("source", "runtime"):
        generate.add_argument(f"--{name}", type=Path, required=True)
    generate.add_argument("--prior-workspace", action="append", type=Path, default=[])
    generate.add_argument("--trajectories", action="append", type=Path, default=[])
    generate.add_argument("--roll-in", type=Path)
    generate.add_argument("--device", default="cpu")
    for name, default in (("train-pools", 1536), ("held-pools", 128), ("workers", 8)):
        generate.add_argument(f"--{name}", type=int, default=default)
    for name in ("data", "parent"):
        train.add_argument(f"--{name}", type=Path, required=True)
    train.add_argument("--typing", choices=("masked", "visible"), required=True)
    train.add_argument("--updates", type=int, default=900)
    train.add_argument("--batch", type=int, default=512)
    train.add_argument("--device", default="cuda")
    train.add_argument("--relabel", type=Path)
    train.add_argument("--relabel-share", type=float, default=0.)
    train.add_argument("--learning-rate", type=float, default=.00016)
    args = parser.parse_args()
    if args.output.exists() or any(isinstance(v, int) and v < 1 for v in vars(args).values()):
        parser.error("Use a new output directory and positive counts")
    if args.mode == "collect" and args.roll_in and args.trajectories:
        parser.error("Recorded expert trajectories cannot be relabelled by the acting student")
    if args.mode == "fit" and (not 0. <= args.relabel_share < 1. or args.relabel_share and not args.relabel):
        parser.error("The relabel share must be within [0, 1) and requires an independent corpus")
    (collect if args.mode == "collect" else fit)(args)


if __name__ == "__main__":
    main()
