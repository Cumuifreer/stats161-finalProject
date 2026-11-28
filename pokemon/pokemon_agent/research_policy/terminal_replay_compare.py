"""Check two locked action-value models at replayed strong-policy decisions."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..battle_league import configure_torch, load_model, make_batch
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from .terminal_gate_audit import digest, estimate, model_identity
from .terminal_replay import ROLE_NAMES, WINDOWS


GATES = (.08, .0, .16)


@torch.inference_mode()
def score(path, registration, models, cards, device):
    with np.load(path, allow_pickle=False) as stream:
        rows = {key: stream[key] for key in stream.files}
    outcomes, anchor = rows["draws"], rows["anchor"]
    support = (outcomes >= 0).all(axis=(2, 3))
    positions = np.flatnonzero(support.sum(1) > 1)
    window = rows["window"][positions]
    rival = np.asarray([game["rival"] for game in registration["games"]])[rows["episode"][positions]]
    pools = rows["root"][positions]
    valid = support[positions].copy()
    where = np.arange(len(positions))
    baseline = anchor[positions]
    if not len(positions) or not valid[where, baseline].all():
        raise ValueError("Missing the frozen action's outcomes")
    valid[where, baseline] = False
    expected = outcomes[positions].mean(axis=(2, 3))
    original = outcomes[positions, baseline]
    best = np.where(valid, expected, -np.inf).argmax(axis=1)
    upper = outcomes[positions, best] - original
    report = {"oracle_menu_upper_bound": estimate(pools, upper.mean(axis=1), upper.mean(axis=(1, 2)) > 0)}
    for name, checkpoint in models.items():
        model = load_model(checkpoint, cards).to(device)
        batch = make_batch(dict(rows, root=rows["episode"], behavior=anchor, teacher=anchor,
                                outcome=np.zeros(len(anchor), dtype=np.float32),
                                branches=outcomes.mean(axis=(2, 3))),
                           device, model.history_steps)[:-4]
        scores = []
        for piece in np.array_split(positions, (len(positions) + 95) // 96):
            _, logits, _ = model(*(field[piece] for field in batch))
            scores.append(logits.float().cpu().numpy())
        q = np.concatenate(scores)
        other = np.where(valid, q, -np.inf).argmax(axis=1)
        delta_logits = q[where, other] - q[where, baseline]
        predicted = np.tanh(delta_logits / 2)
        paired = outcomes[positions, other] - original
        effects = paired.mean(axis=1)
        decision = predicted > GATES[0]
        report[name] = {"pair_rmse": float(np.sqrt(np.mean((predicted - effects.mean(axis=1)) ** 2))),
                        "thresholds": {str(gate): estimate(pools, effects, predicted > gate) for gate in GATES},
                        "by_window": {label: estimate(pools[mask], effects[mask], decision[mask])
                                      for i, label in enumerate(WINDOWS) if (mask := window == i).any()},
                        "by_rival": {label: estimate(pools[mask], effects[mask], decision[mask])
                                     for label in sorted(set(rival)) if (mask := rival == label).any()}}
        if "action_roles" in rows:
            if tuple(registration["action_roles"]) != ROLE_NAMES:
                raise ValueError("Tactical role labels differ from the registered vocabulary")
            added = rows["action_roles"][positions, other] & ~rows["action_roles"][positions, baseline]
            report[name]["by_added_role"] = {
                role: estimate(pools[mask], effects[mask], decision[mask])
                for i, role in enumerate(ROLE_NAMES) if (mask := (added & (1 << i)) != 0).any()
            }
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("register", "evaluate"))
    cli.add_argument("--replay", type=Path, required=True)
    cli.add_argument("--parent", type=Path, required=True)
    cli.add_argument("--candidate", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    models = {"parent": args.parent, "candidate": args.candidate}
    replay = args.replay / "registration.json"
    identity = {"replay_registration": digest(replay), "source": digest(Path(__file__)),
                "models": {name: model_identity(path) for name, path in models.items()},
                "thresholds": list(GATES), "primary_gate": GATES[0]}
    registration = args.output / "registration.json"
    result = args.output / "audit.json"
    if args.stage == "register":
        if registration.exists():
            cli.error("The protocol is already locked")
        save(registration, identity)
        return
    if result.exists() or read(registration) != identity:
        cli.error("Use the original locked replay and models")
    data = args.replay / "replay.npz"
    actual = digest(data)
    if read(args.replay / "completed.json")["data_sha256"] != actual:
        raise ValueError("Replay data differs from the completed collection")
    configure_torch()
    report = score(data, read(replay), models, read(CATALOG), torch.device("cuda"))
    save(result, {"registration_sha256": digest(registration), "data_sha256": actual, **report})
    print(result)


if __name__ == "__main__":
    main()
