"""Learn relative lineup values from matched, terminal Preview continuations."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch import nn

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from .pikapro_imitation import native_runtime
from .pikapro_league import choose, legal_view, load_policy
from .pikapro_parity import WHEEL
from .pikapro_selfplay import shared_actions, simulation


MARGIN = .08


class LineupMenu:
    """Keep six reserve choices and six other ordered leads from the anchor."""

    def __init__(self, space, allowed):
        groups = {}
        for i, index in enumerate(allowed):
            if index >= space.joint_size:
                a, b, c, d = space.preview_order(int(index - space.joint_size))
                groups.setdefault((a, b, *sorted((c, d))), []).append(i)
        ordered = sorted(groups)
        self.representatives = np.asarray([groups[key] for key in ordered])
        self.leads = [key[:2] for key in ordered]
        if self.representatives.shape != (180, 2):
            raise ValueError("Expected the 360 ordered six-to-four course actions")

    def __call__(self, logits):
        scores = logits.detach().cpu().numpy()[..., self.representatives].max(-1)
        menus = []
        for row in np.argsort(-scores, axis=-1, kind="stable"):
            opening = self.leads[row[0]]
            reserve = [index for index in row if self.leads[index] == opening]
            seen = {opening}
            alternatives = []
            for index in row:
                lead = self.leads[index]
                if lead not in seen:
                    alternatives.append(index)
                    seen.add(lead)
                if len(alternatives) == 6:
                    break
            menus.append(self.representatives[reserve + alternatives, 0])
        return torch.as_tensor(np.stack(menus), device=logits.device)


def selected_index(deltas):
    high, index = deltas.max(-1)
    return torch.where(high >= MARGIN, index, 0)


class LineupReranker(nn.Module):
    action_context = None

    def __init__(self, anchor, ranked, space, allowed):
        super().__init__()
        self.anchor, self.ranked = anchor, ranked
        self.menu = LineupMenu(space, allowed)

    def forward(self, observation):
        baseline, value = self.anchor(observation)
        candidates = self.menu(baseline.reshape(1, -1))
        logits, _ = self.ranked(observation)
        relative = logits.reshape(1, -1).gather(1, candidates)
        index = candidates[0, selected_index(relative - relative[:, :1]).item()]
        choices = baseline.clone()
        choices[index] = baseline.max() + 1
        return choices, value


@torch.no_grad()
def branch(env, seed, orders, our_policy, rival, allowed, device, rows, sides):
    initial = env.reset(seed=seed)
    if not initial.masks[rows[:, None], np.arange(2), orders].all():
        raise RuntimeError("A forced lineup was outside the Rust legal menu")
    step = env.step(orders)
    finish = np.zeros(len(rows), dtype=bool)
    results = np.full(len(rows), np.nan, dtype=np.float32)
    for _ in range(256):
        decided = step.terminated & ~finish
        results[decided] = np.where(step.winner[decided] < 0, .5, step.winner[decided] == sides[decided])
        finish |= step.done
        if finish.all():
            return results
        actions, _ = choose(step, our_policy, (rival,), rows, sides, np.zeros_like(rows), allowed, device)
        step = env.step(actions)
    raise RuntimeError("Lineup continuation took more than 256 decision rounds")


@torch.no_grad()
def panel(rl, teams, roles, seed, draft, ours, rivals, allowed, device, threads):
    env = simulation(rl, threads, [pair for pair in teams for _ in range(2)], len(teams) * 2, seed)
    menu = LineupMenu(env.space, allowed)
    step = env.reset(seed=seed)
    rows = np.arange(len(step.episode))
    sides = rows % 2
    obs, legal, acting = legal_view(step, rows, sides, allowed, device)
    other, foe_legal, foe_acting = legal_view(step, rows, 1 - sides, allowed, device)
    foe_order = menu(rivals[0](other)[0])[:, :1]
    if not acting.all() or not foe_acting.all() or not foe_legal.gather(1, foe_order).all():
        raise RuntimeError("The panel must begin at legal simultaneous Preview")
    initial = np.full((len(rows), 2), -1, dtype=np.int64)
    initial[rows, 1 - sides] = allowed[foe_order[:, 0].cpu().numpy()]
    indices = menu(draft(obs)[0])
    if not legal.gather(1, indices).all():
        raise RuntimeError("The shortlist contains illegal native actions")
    # The same numbered episodes, teams and base RNG seeds are recreated for every
    # alternative and executor. A second base seed supplies an independent repeat.
    samples = []
    for draw in (seed, seed + 1):
        scores = []
        for us, foe in roles:
            effects = []
            for lineup in indices.cpu().numpy().T:
                orders = initial.copy()
                orders[rows, sides] = allowed[lineup]
                effects.append(branch(env, draw, orders, ours[us], rivals[foe], allowed, device, rows, sides))
            scores.append(np.stack(effects, -1))
        samples.append(np.stack(scores, 1))
    return obs.cpu().numpy(), indices.cpu().numpy(), np.stack(samples, 1)


def target(outcomes):
    relative = outcomes - outcomes[..., :1]
    finite = np.isfinite(relative)
    return np.nansum(relative, axis=(1, 2)) / finite.sum(axis=(1, 2)).clip(min=1)


def evaluate_holdout(outcomes, selected):
    values = np.take_along_axis(outcomes, selected[:, None, None, None], axis=-1)[..., 0]
    base = outcomes[..., 0]
    differences = np.nanmean(values - base, axis=(1, 2)).reshape(-1, 2).mean(1)
    if not np.isfinite(differences).all():
        raise RuntimeError("A held pool has a missing paired estimate")
    paired = differences.astype(float).tolist()
    return {"anchor": float(np.nanmean(base)), "selected": float(np.nanmean(values)),
            "shift": mean(paired), "pool_ci95": mean_ci(paired),
            "changed": int(np.count_nonzero(selected))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "teams", "anchor", "output", "data"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--alternate", required=True, type=Path)
    parser.add_argument("--rivals", nargs=2, required=True, type=Path)
    parser.add_argument("--fit-pools", nargs="+", type=int, required=True)
    parser.add_argument("--resume-panel", action="store_true", help="Fit from a verified completed simulation panel")
    for name, default in (("batch", 192), ("threads", 8), ("updates", 240), ("seed", 915751)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if (args.data.exists() != args.resume_panel or args.output.exists()
            or min(args.batch, args.threads, args.updates, *args.fit_pools) < 1):
        parser.error("Use fresh output paths, or --resume-panel with a completed panel, and positive sample sizes")
    _, rl = native_runtime(args)
    teams_path = args.teams / "teams.json"
    registration = args.teams / "registration.json"
    if sha256(teams_path.read_bytes()).hexdigest() != read(registration)["teams_sha256"]:
        raise ValueError("Teams changed since registration")
    teams = read(teams_path)
    if len(set(args.fit_pools)) != len(args.fit_pools) or max(args.fit_pools) > len(teams["train"]):
        parser.error("Choose distinct available training set sizes")
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    probe = simulation(rl, args.threads, teams["train"][:2], 2, args.seed)
    allowed = shared_actions(probe.space)
    del probe
    anchor, config = load_policy(args.anchor, allowed, device)
    alternate, _ = load_policy(args.alternate, allowed, device)
    rivals = [load_policy(path, allowed, device)[0].eval() for path in args.rivals]
    anchor.eval()
    alternate.eval()
    if any(net.action_context is not None for net in (anchor, alternate, *rivals)):
        raise ValueError("Use legacy public-observation checkpoints")
    paths = [Path(__file__), teams_path, registration, args.anchor, args.alternate, *args.rivals]
    paths.extend(path.parent / "config.json" for path in (args.anchor, args.alternate, *args.rivals))
    paths.extend(Path(__file__).with_name(name) for name in (
        "pikapro_league.py", "pikapro_selfplay.py", "pikapro_imitation.py", "pikapro_entities.py"))
    lock = {str(p): sha256(p.read_bytes()).hexdigest() for p in paths}
    roles = ((0, 0), (1, 0), (0, 1), (1, 1))
    manifest = {"source": lock, "wheel_sha256": WHEEL, "fit_pools": args.fit_pools,
                "allowed": allowed.tolist(), "roles": list(map(list, roles)), "margin": MARGIN, "seed": args.seed,
                "batch": args.batch, "threads": args.threads, "updates": args.updates, "api_attempts": 0}
    panel_registration = args.data / "registration.json"
    complete_file = args.data / "collection-complete.json"
    data = {}
    populations = {"train": teams["train"][:max(args.fit_pools)], "held": teams["held"]}
    if args.resume_panel:
        expected = read(panel_registration)
        former = args.data / "collector-source.py.txt"
        if former.exists():
            manifest = manifest | {"source": lock | {str(Path(__file__)): sha256(former.read_bytes()).hexdigest()}}
        if expected != manifest:
            raise ValueError("The cached panel's source or locked inputs differ")
        complete = read(complete_file)
        for fold, population in populations.items():
            path = args.data / f"{fold}.npz"
            if sha256(path.read_bytes()).hexdigest() != complete["shards"][fold]:
                raise ValueError("A completed panel shard changed before fitting")
            with np.load(path) as archive:
                obs, indices, outcomes = (archive[name] for name in ("obs", "candidates", "terminal"))
                if outcomes.shape != (2 * len(population), 2, len(roles), 12):
                    raise ValueError("A completed panel is missing paired outcomes")
                data[fold] = (obs, indices, outcomes)
    else:
        save(panel_registration, manifest)
        hashes = {}
        for fold, population in populations.items():
            shards = []
            for offset in range(0, len(population), args.batch):
                seed = args.seed + offset * 10 + (1000000 if fold == "held" else 0)
                parts = panel(rl, population[offset:offset + args.batch], roles, seed,
                              anchor, (anchor, alternate), rivals, allowed, device, args.threads)
                shards.append(parts)
                print(fold, offset + len(parts[0]) // 2, "/", len(population), flush=True)
            obs, indices, outcomes = (np.concatenate(group) for group in zip(*shards, strict=True))
            path = args.data / f"{fold}.npz"
            np.savez_compressed(path, obs=obs, candidates=indices, terminal=outcomes)
            hashes[fold] = sha256(path.read_bytes()).hexdigest()
            data[fold] = (obs, indices, outcomes)
        complete = {"panel_seconds": perf_counter() - start, "shards": hashes}
        save(complete_file, complete)
    held_obs, held_indices, held_outcomes = data["held"]
    independent = [evaluate_holdout(held_outcomes[:, 1 - draw:2 - draw],
                   selected_index(torch.from_numpy(target(held_outcomes[:, draw:draw + 1]))).numpy())
                   for draw in (0, 1)]
    transfer = {}
    for us in (0, 1):
        choices = selected_index(torch.from_numpy(target(held_outcomes[:, :, us::2]))).numpy()
        transfer[str(us)] = evaluate_holdout(held_outcomes[:, :, (1 - us)::2], choices)
    report = {"panel_seconds": complete["panel_seconds"], "independent_draw_oracle": independent, "executor_transfer": transfer,
              "native_battles": {name: {"terminal": int(np.isfinite(x).sum()), "truncated": int(np.isnan(x).sum())}
                                 for name, (_, _, x) in data.items()}, "fits": {}}
    x, indices, outcomes = data["train"]
    for count in args.fit_pools:
        model, _ = load_policy(args.anchor, allowed, device)
        model.train()
        train_obs = torch.from_numpy(x[:2 * count]).to(device)
        train_menu = torch.from_numpy(indices[:2 * count]).to(device)
        labels = torch.from_numpy(target(outcomes[:2 * count])).to(device, dtype=torch.float32)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
        rng = torch.Generator(device=device).manual_seed(args.seed + 3)
        trained = perf_counter()
        for _ in range(args.updates):
            ids = torch.randint(len(train_obs), (192,), device=device, generator=rng)
            logits, _ = model(train_obs[ids])
            picked = logits.gather(1, train_menu[ids])
            loss = nn.functional.smooth_l1_loss(picked - picked[:, :1], labels[ids], beta=.20)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .8)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits, _ = model(torch.from_numpy(held_obs).to(device))
            rank = logits.gather(1, torch.from_numpy(held_indices).to(device))
            fit = evaluate_holdout(held_outcomes, selected_index(rank - rank[:, :1]).cpu().numpy())
        report["fits"][str(count)] = fit | {"wall_seconds": perf_counter() - trained, "final_loss": loss.item()}
        folder = args.output / f"train-{count}"
        save(folder / "config.json", config | {"paired_lineup_training_pools": count, "updates": args.updates,
             "paired_lineup_anchor_sha256": lock[str(args.anchor)],
             "panel_registration_sha256": sha256(panel_registration.read_bytes()).hexdigest()})
        torch.save(model.state_dict(), folder / "selected.pt")
        print(count, report["fits"][str(count)], flush=True)
    if any(sha256(Path(name).read_bytes()).hexdigest() != digest for name, digest in lock.items()):
        raise RuntimeError("Training inputs changed")
    save(args.output / "report.json", report | {"peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
         "fitting_source": lock, "resumed_panel": args.resume_panel})


if __name__ == "__main__":
    main()
