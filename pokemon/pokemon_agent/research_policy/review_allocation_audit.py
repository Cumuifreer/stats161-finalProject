"""Compare two equal-width review lists on previously collected development continuations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..battle_league import configure_torch, load_model, make_batch
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from .terminal_gate_audit import digest, estimate, model_identity


MIN_VALUE_DIFFERENCE = .08


def cross_check(outcomes, anchors, lists):
    """Choose using one seed split and score with the other."""
    positions = np.arange(len(anchors))
    picked = {name: [] for name in lists}
    effects = []
    for half in (0, 1):
        reviews = outcomes[..., half::2].mean(axis=(2, 3))
        paired_test = outcomes[..., 1 - half::2]
        for name, contender in lists.items():
            better = reviews[positions, contender] > reviews[positions, anchors]
            picked[name].append(np.where(better, contender, anchors))
        difference = paired_test[positions, picked["model"][-1]] - paired_test[positions, picked["tactical"][-1]]
        effects.append(difference.reshape(len(positions), -1))
    choices_differ = (np.asarray(picked["model"]) != np.asarray(picked["tactical"])).any(axis=0)
    return np.concatenate(effects, axis=1), choices_differ


@torch.inference_mode()
def measure(folder, model):
    file = folder / "replay.npz"
    verified = read(folder / "completed.json")
    if verified["data_sha256"] != digest(file):
        raise ValueError("The replay dataset has changed")
    plan = read(folder / "registration.json")
    with np.load(file, allow_pickle=False) as source:
        rows = {name: source[name] for name in source.files}
    outcomes = rows["draws"]
    if outcomes.shape[-1] < 4 or outcomes.shape[-1] % 2:
        raise ValueError("Each continuation needs two even seed groups")
    observed = (outcomes >= 0).all(axis=(2, 3))
    mask = (observed.sum(1) >= 3) & observed[np.arange(len(observed)), rows["anchor"]]
    selected = np.flatnonzero(mask)
    if not len(selected):
        raise ValueError("No positions with two scored alternatives to the recorded move")
    roots, anchors, tokens = rows["root"][selected], rows["anchor"][selected], np.arange(len(selected))
    allowed = observed[selected].copy()
    allowed[tokens, anchors] = False
    original = allowed.argmax(axis=1)
    cards = read(CATALOG)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model, cards).to(device)
    features = make_batch(dict(rows, root=rows["episode"], teacher=rows["anchor"], behavior=rows["anchor"],
                               outcome=np.zeros(len(observed), dtype=np.float32), branches=outcomes.mean(axis=(2, 3))),
                          device, model.history_steps)[:-4]
    values = []
    for batch in np.array_split(selected, (len(selected) + 95) // 96):
        _, logits, _ = model(*(feature[batch] for feature in features))
        values.append(logits.float().cpu().numpy())
    q = np.concatenate(values)
    preferred = np.where(allowed, q, -np.inf).argmax(axis=1)
    gain = np.tanh((q[tokens, preferred] - q[tokens, original]) / 2)
    nominee = np.where(gain >= MIN_VALUE_DIFFERENCE, preferred, original)
    effects, changed = cross_check(outcomes[selected], anchors, {"tactical": original, "model": nominee})
    rival = np.asarray([record["rival"] for record in plan["games"]])[rows["episode"][selected]]
    return {"registered_model": "paired terminal value", "review_width": 2, "primary_gap": MIN_VALUE_DIFFERENCE,
            "changed_nominees": int((nominee != original).sum()), "overall": estimate(roots, effects, changed),
            "opponents": {name: estimate(roots[subset], effects[subset], changed[subset])
                          for name in sorted(set(rival)) if (subset := rival == name).any()}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh report path")
    configure_torch()
    result = {"source_sha256": digest(Path(__file__)), "corpus": digest(args.replay / "registration.json"),
              "checkpoint": model_identity(args.checkpoint), "stage": "development replay diagnostic",
              **measure(args.replay, args.checkpoint)}
    save(args.output, result)
    print(result["overall"], flush=True)


if __name__ == "__main__":
    main()
