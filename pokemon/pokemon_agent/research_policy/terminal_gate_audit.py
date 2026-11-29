"""Lock a terminal-value intervention on development data and test it on fresh pools."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from ..battle_league import configure_torch, load_model, make_batch
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..sim import fingerprint
from .terminal_panel import FIELDS, TREATMENTS


GATES = (.08, .16, .24)
BOOTSTRAP_DRAWS = 8_000
PANEL_MANIFEST = "pools.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def model_identity(checkpoint):
    return {name: digest(checkpoint / name) for name in ("config.json", "state_dict.pt")}


def record_identity(source, evaluation, checkpoint):
    return {
        "method": digest(Path(__file__)),
        "development": digest(source / PANEL_MANIFEST),
        "evaluation": digest(evaluation / PANEL_MANIFEST),
        "checkpoint": model_identity(checkpoint),
        "scope": "Joint continuation, action-value choice among three labeled alternatives",
        "thresholds": list(GATES),
        "cluster_bootstrap_draws": BOOTSTRAP_DRAWS,
    }


@torch.inference_mode()
def predict(path, cards, model, device, *, previous_holdout):
    manifest = read(path / PANEL_MANIFEST)
    complete = read(path / "completed.json")
    if manifest["catalog"] != fingerprint(cards) or complete["counts"]["games"] != 2 * len(manifest["pools"]):
        raise ValueError("Require a complete panel from the same catalog")
    if tuple(manifest["treatments"]) != TREATMENTS:
        raise ValueError("Continuation sources changed")
    records, digests, seen = [], {}, set()
    for shard in sorted(path.glob("*.npz")):
        with np.load(shard, allow_pickle=False) as stream:
            rows = {field: stream[field] for field in FIELDS}
        digests[shard.name] = digest(shard)
        pools = rows["root"] // 4
        shard_pools = set(map(int, pools))
        if seen.intersection(shard_pools) or any(str(pool) not in manifest["pools"] for pool in shard_pools):
            raise ValueError("Unregistered or duplicated pool in panel")
        seen.update(shard_pools)
        labels = rows["terminal_draws"]
        if labels.shape[-1] != manifest["draws"] or not np.allclose(labels.mean(axis=-1), rows["branches"]):
            raise ValueError("Inconsistent paired outcome draws")
        support = (labels >= 0).all(axis=-1)
        selected = (support.sum(axis=1) == 3) & support[np.arange(len(pools)), rows["behavior"]]
        if (support & ~rows["legal"]).any():
            raise ValueError("Labeled action outside the legal menu")
        if previous_holdout:
            selected &= np.fromiter((int(manifest["pools"][str(pool)][:8], 16) % 8 == 0 for pool in pools),
                                    dtype=np.bool_, count=len(pools))
        indices = np.flatnonzero(selected)
        if not len(indices):
            continue
        features = make_batch(rows, torch.device("cpu"), model.history_steps)[:-4]
        for batch in np.array_split(indices, (len(indices) + 191) // 192):
            _, values, _ = model(*(field[batch].to(device) for field in features))
            values = values.sigmoid().cpu().numpy()
            anchor = rows["behavior"][batch]
            keep = support[batch].copy()
            keep[np.arange(len(batch)), anchor] = False
            alternative = np.where(keep, values, -np.inf).argmax(axis=1)
            actual = labels[batch, alternative] - labels[batch, anchor]
            advantage = values[np.arange(len(batch)), alternative] - values[np.arange(len(batch)), anchor]
            records.append((pools[batch], rows["turn"][batch], rows["rival"][batch], advantage, actual))
    if not records or seen != set(map(int, manifest["pools"])):
        raise ValueError("Missing pools or untreated paired outcomes")
    return tuple(np.concatenate(column) for column in zip(*records, strict=True)), digests


def estimate(pools, draws, selection):
    _, index = np.unique(pools, return_inverse=True)
    effects = np.where(selection, draws.mean(axis=1), 0.)
    clusters = np.bincount(index, weights=effects) / np.bincount(index)
    rng = np.random.default_rng(48752023)
    sampled = clusters[rng.integers(len(clusters), size=(BOOTSTRAP_DRAWS, len(clusters)))].mean(axis=1)
    chosen = effects[selection]
    midpoint = draws.shape[1] // 2
    left, right = draws[selection, :midpoint].mean(1), draws[selection, midpoint:].mean(1)
    both_decisive = (left != 0) & (right != 0)
    return {
        "positions": len(pools), "pools": len(clusters), "changes": int(selection.sum()),
        "delta": float(clusters.mean()), "paired_ci95": np.quantile(sampled, [.025, .975]).tolist(),
        "conditional_delta": float(chosen.mean()) if len(chosen) else None,
        "improved": int((chosen > 0).sum()), "harmed": int((chosen < 0).sum()),
        "same_sign_separate_draws": int((both_decisive & (np.sign(left) == np.sign(right))).sum()),
        "decisive_separate_draws": int(both_decisive.sum()),
    }


def calibrate(records):
    pools, _, _, advantage, draws = records
    trials = [dict(estimate(pools, draws, advantage >= gate), threshold=gate) for gate in GATES]
    supported = [row for row in trials if row["changes"] >= 25 and row["paired_ci95"][0] > 0]
    best = max(supported, key=lambda row: row["paired_ci95"][0], default=None)
    return trials, None if best is None else best["threshold"]


def describe(records, gate):
    pools, turns, rivals, advantage, draws = records
    chosen = advantage >= gate if gate is not None else np.zeros(len(pools), dtype=bool)
    paired_error = advantage - draws.mean(axis=1)
    return {"locked": estimate(pools, draws, chosen),
            "paired_rmse": float(np.sqrt(np.mean(paired_error ** 2))),
            "secondary_fixed_thresholds": {
                str(gate): estimate(pools, draws, advantage >= gate) for gate in GATES},
            "by_continuation": {
                name: estimate(pools[mask], draws[mask], chosen[mask]) for index, name in enumerate(TREATMENTS)
                if (mask := rivals == index).any()},
            "by_turn": {
                str(turn): estimate(pools[mask], draws[mask], chosen[mask]) for turn in map(int, np.unique(turns))
                if (mask := turns == turn).any()}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("register", "evaluate"))
    cli.add_argument("--development", type=Path, required=True)
    cli.add_argument("--evaluation", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    registration = args.output / "registration.json"
    result = args.output / "audit.json"
    target = registration if args.stage == "register" else result
    if target.exists():
        cli.error("The output for this stage has already been locked")
    configure_torch()
    cards = read(CATALOG)
    development = read(args.development / PANEL_MANIFEST)
    evaluation = read(args.evaluation / PANEL_MANIFEST)
    if set(development["pools"].values()) & set(evaluation["pools"].values()):
        raise ValueError("Gate evaluation needs unused pools")
    identity = record_identity(args.development, args.evaluation, args.checkpoint)
    locked = read(registration) if args.stage == "evaluate" else None
    if locked and locked["identity"] != identity:
        raise ValueError("Gate inputs changed after registration")
    device = torch.device(args.device)
    model = load_model(args.checkpoint, cards).to(device)
    if args.stage == "register":
        records, shards = predict(args.development, cards, model, device, previous_holdout=True)
        trials, gate = calibrate(records)
        summary = {"identity": identity, "development_shards": shards, "calibration": trials, "threshold": gate}
    else:
        records, shards = predict(args.evaluation, cards, model, device, previous_holdout=False)
        if record_identity(args.development, args.evaluation, args.checkpoint) != identity:
            raise ValueError("Gate inputs changed during evaluation")
        summary = {"registration_sha256": digest(registration), "evaluation_shards": shards,
                   "threshold": locked["threshold"], **describe(records, locked["threshold"])}
    save(target, summary)
    print(target)


if __name__ == "__main__":
    main()
