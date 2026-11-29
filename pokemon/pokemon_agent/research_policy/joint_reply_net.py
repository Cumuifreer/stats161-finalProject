"""Train and serve a state-conditioned ranker over the full joint legal menu."""

import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..battle_league import configure_torch
from ..draft_league import read, save
from ..features import BattleEncoder
from .joint_reply_data import VERSION
from .terminal_gate_audit import digest


class JointReplyNetwork(nn.Module):
    def __init__(self, state_size, action_size, width, action_width, tail_head=False):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(state_size, width), nn.LayerNorm(width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                     nn.Linear(width, action_width))
        self.proposal = nn.Sequential(nn.Linear(action_size, action_width), nn.SiLU(),
                                      nn.Linear(action_width, action_width))
        self.score = nn.Sequential(nn.SiLU(), nn.Linear(action_width, 1))
        self.tail = nn.Sequential(nn.SiLU(), nn.Linear(action_width, 1)) if tail_head else None

    def forward(self, state, actions):
        return self.scores(state, actions)[0]

    def scores(self, state, actions):
        context = self.context(state)[:, None]
        proposal = self.proposal(actions)
        joined = proposal + context + proposal * context
        return self.score(joined).squeeze(-1), self.tail(joined).squeeze(-1) if self.tail is not None else None


class FullLegalReplies:
    def __init__(self, profiles, checkpoint):
        config = read(checkpoint / "config.json")
        if config["corpus_version"] != VERSION:
            raise ValueError("Reply encoder and checkpoint versions differ")
        self.encoder = BattleEncoder(profiles)
        self.model = JointReplyNetwork(**config["network"]).eval()
        self.model.load_state_dict(torch.load(checkpoint / "state_dict.pt", weights_only=True, map_location="cpu"))

    @torch.inference_mode()
    def infer(self, decision, history):
        features = self.encoder.encode(decision, history=history)
        state = torch.tensor([features.state], dtype=torch.float32)
        actions = torch.tensor([features.actions], dtype=torch.float32)
        scores, tail = self.model.scores(state, actions)
        menu = [decision.actions[i] for i in features.action_indices]
        return scores[0], tail[0] if tail is not None else None, menu


class Dataset:
    def __init__(self, source, device):
        self.registration = read(source / "pools.json")
        completed = read(source / "completed.json")
        self.source_lock = {name: digest(source / name) for name in ("pools.json", "completed.json")}
        self.shards = completed["shards"]
        if self.registration["version"] != VERSION:
            raise ValueError("Use a completed compatible reply corpus")
        columns = {name: [] for name in ("state", "actions", "roots", "teacher", "target", "lengths")}
        for name, facts in self.shards.items():
            path = source / name
            if digest(path) != facts["sha256"]:
                raise ValueError(f"Demonstration changed at {path}")
            with np.load(path, allow_pickle=False) as data:
                lengths = np.diff(data["offsets"])
                if len(lengths) != facts["positions"] or lengths.sum() != facts["actions"]:
                    raise ValueError(f"The joint action offsets at {path} are incomplete")
                if np.any(data["target"] < 0) or np.any(data["target"] >= lengths):
                    raise ValueError(f"Recorded action outside the legal menu at {path}")
                for column in columns:
                    columns[column].append(lengths if column == "lengths" else data[column])
        rows = {name: np.concatenate(parts) for name, parts in columns.items()}
        self.state = torch.as_tensor(rows["state"], device=device, dtype=torch.float16)
        self.actions = torch.as_tensor(rows["actions"], device=device, dtype=torch.float16)
        self.labels = torch.as_tensor(rows["target"], device=device, dtype=torch.long)
        self.offsets = np.concatenate(([0], np.cumsum(rows["lengths"])))
        self.lengths, self.roots, self.teacher = rows["lengths"], rows["roots"], rows["teacher"]
        self.device = device

    def split(self):
        pools = self.registration["pools"]
        unseen = self.registration["teachers"].index(self.registration["unseen_teacher"])
        bucket = np.asarray([int(pools[str(root)][:10], 16) % 20 for root in self.roots])
        seen = self.teacher != unseen
        return {name: np.flatnonzero(mask) for name, mask in (
            ("train", seen & (bucket < 14)), ("validation", seen & (bucket >= 14) & (bucket < 17)),
            ("seen_held", seen & (bucket >= 17)), ("unseen_family", ~seen),
        )}

    def batch(self, indices):
        lengths = self.lengths[indices]
        i = torch.as_tensor(indices, device=self.device)
        columns = torch.arange(int(lengths.max()), device=self.device)[None, :]
        legal = columns < torch.as_tensor(lengths, device=self.device)[:, None]
        start = torch.as_tensor(self.offsets[indices], device=self.device)[:, None]
        action = self.actions[start + torch.where(legal, columns, 0)]
        return self.state[i].float(), action.float(), legal, self.labels[i]


def batches(indices, maximum):
    for start in range(0, len(indices), maximum):
        yield indices[start:start + maximum]


def conditional_loss(tail, actions, legal, labels, cutoff):
    ranks = (actions[:, :, 2] * (legal.sum(dim=1, keepdim=True) - 1)).round()
    outside = (ranks >= cutoff) & legal
    target_outside = outside.gather(1, labels[:, None]).squeeze(1)
    # Keep the target legal for in-menu examples, which receive zero auxiliary loss.
    mask = outside.scatter(1, labels[:, None], True)
    scores = tail.masked_fill(~mask, -torch.inf)
    losses = F.cross_entropy(scores, labels, reduction="none") * target_outside
    return losses, target_outside, scores


@torch.inference_mode()
def evaluate(net, corpus, indices, batch_size):
    net.eval()
    tallies = Counter()
    for group in batches(indices, batch_size):
        state, actions, legal, target = corpus.batch(group)
        logits, tail = net.scores(state, actions)
        scores = logits.masked_fill(~legal, -torch.inf)
        probabilities = scores.log_softmax(dim=-1)
        n = len(group)
        model_order = scores.argsort(descending=True, dim=1)
        tactical = actions[:, :, 2].masked_fill(~legal, torch.inf)
        tactical_order = tactical.argsort(dim=1)
        missed = ~tactical_order[:, :8].eq(target[:, None]).any(dim=1)
        tallies["rows"] += n
        tallies["nll_sum"] += float(F.nll_loss(probabilities, target, reduction="sum"))
        tallies["tactical_misses"] += int(missed.sum())
        tallies["model_top1_on_misses"] += int((missed & model_order[:, 0].eq(target)).sum())
        if tail is not None:
            losses, outside, restricted = conditional_loss(tail, actions, legal, target, 8)
            tallies["tail_count"] += int(outside.sum())
            tallies["tail_loss"] += float(losses.sum())
            tallies["tail_top1"] += int((outside & restricted.argmax(1).eq(target)).sum())
        for label, order in (("model", model_order), ("tactical", tactical_order)):
            for width in (1, 4, 8):
                tallies[f"{label}_top{width}"] += int(order[:, :width].eq(target[:, None]).any(dim=1).sum())
    result = dict(tallies)
    result["nll"] = tallies["nll_sum"] / tallies["rows"]
    if tallies["tail_count"]:
        result["tail_nll"] = tallies["tail_loss"] / tallies["tail_count"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--action-width", type=int, default=160)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--seed", type=int, default=49102)
    parser.add_argument("--data-fraction", type=float, default=1.)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--objective", choices=("imitation", "tail-weighted", "conditional-tail"), required=True)
    args = parser.parse_args()
    if (args.output.exists() or min(args.epochs, args.width, args.action_width, args.batch) < 1
            or not 0 < args.data_fraction <= 1 or (args.max_updates is not None and args.max_updates < 1)):
        parser.error("Use a fresh output and positive training sizes")
    configure_torch()
    torch.manual_seed(args.seed)
    generator = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    began = perf_counter()
    corpus = Dataset(args.source, device)
    partitions = corpus.split()
    if any(len(rows) == 0 for rows in partitions.values()):
        raise ValueError("All four card-pool/teacher partitions need rows")
    train, validation = partitions["train"], partitions["validation"]
    if args.data_fraction < 1:
        order = np.unique(corpus.roots[train])
        np.random.default_rng(args.seed + 1).shuffle(order)
        subset = order[:max(1, int(len(order) * args.data_fraction))]
        train = partitions["train"] = train[np.isin(corpus.roots[train], subset)]
    shapes = dict(state_size=corpus.state.shape[-1], action_size=corpus.actions.shape[-1],
                  width=args.width, action_width=args.action_width, tail_head=args.objective == "conditional-tail")
    model = JointReplyNetwork(**shapes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.015)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" and torch.cuda.is_bf16_supported() else nullcontext()
    split_report = {name: {"positions": len(rows), "pools": len(set(corpus.roots[rows])),
                           "teachers": dict(Counter(corpus.registration["teachers"][i] for i in corpus.teacher[rows]))}
                    for name, rows in partitions.items()}
    save(args.output / "registration.json", {"corpus": str(args.source), "corpus_sha256": corpus.source_lock,
        "source_sha256": digest(Path(__file__)), "network": shapes, "num_parameters": sum(p.numel() for p in model.parameters()),
        "objective": args.objective, "epochs": args.epochs, "seed": args.seed, "batch": args.batch,
        "data_fraction": args.data_fraction, "max_updates": args.max_updates, "splits": split_report,
        "validation_selection": "minimum NLL + 0.35 * conditional NLL (auxiliary arm)",
        "test_only": ["seen_held", "unseen_family"]})
    data_seconds = perf_counter() - began
    began, best, fitted_epoch, history = perf_counter(), float("inf"), None, []
    updates = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        training_loss = torch.zeros((), device=device)
        shown = 0
        for group in batches(generator.permutation(train), args.batch):
            state, actions, legal, labels = corpus.batch(group)
            with amp:
                logits, tail = model.scores(state, actions)
                scores = logits.float().masked_fill(~legal, -torch.inf)
                cross_entropy = F.cross_entropy(scores, labels, reduction="none")
                if args.objective == "tail-weighted":
                    relative_rank = actions[torch.arange(len(group), device=device), labels, 2]
                    weight = 1 + 2 * relative_rank.sqrt()
                    loss = (cross_entropy * weight).sum() / weight.sum()
                else:
                    loss = cross_entropy.mean()
                if tail is not None:
                    cutoff = int(generator.integers(4, 13))
                    tail_losses, outside, _ = conditional_loss(tail.float(), actions, legal, labels, cutoff)
                    loss = loss + .65 * tail_losses.sum() / outside.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            training_loss += loss.detach() * len(group)
            shown += len(group)
            updates += 1
            if updates == args.max_updates:
                break
        metric = evaluate(model, corpus, validation, args.batch)
        selection = metric["nll"] + .35 * metric.get("tail_nll", 0.)
        history.append({"epoch": epoch, "training_loss": float(training_loss) / shown, "validation": metric,
                        "positions_seen": shown, "updates": updates,
                        "seconds": perf_counter() - began})
        if selection < best:
            best, fitted_epoch = selection, epoch
            fitted = {key: tensor.detach().to("cpu", copy=True) for key, tensor in model.state_dict().items()}
        print(epoch, round(history[-1]["training_loss"], 4), round(metric["nll"], 4), flush=True)
        if updates == args.max_updates:
            break
    if fitted_epoch is None:
        raise RuntimeError("The network did not learn finite reply probabilities")
    torch.save(fitted, args.output / "state_dict.pt")
    save(args.output / "config.json", {"corpus_version": VERSION, "network": shapes, "selected_epoch": fitted_epoch,
                                        "objective": args.objective})
    model.load_state_dict(fitted)
    report = {name: evaluate(model, corpus, partitions[name], args.batch)
              for name in ("seen_held", "unseen_family")}
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    save(args.output / "training.json", {"rows": split_report, "curve": history, "held": report,
        "device": str(device), "peak_cuda_bytes": peak, "data_seconds": data_seconds,
        "training_and_report_seconds": perf_counter() - began, "state_dict_sha256": digest(args.output / "state_dict.pt")})


if __name__ == "__main__":
    main()
