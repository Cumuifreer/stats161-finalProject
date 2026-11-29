"""Measure a joint policy head by phase and by legal switching decisions."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..draft_leaf import CATALOG
from ..draft_league import read, save
from . import pikapro_imitation, pikapro_matches, pikapro_selfplay
from .pikapro_entities import ENTITY_MODELS, SLOT_CHOICES
from .terminal_gate_audit import digest


@torch.inference_mode()
def audit(model, allowed, data, manifest, device):
    if manifest["action_indices"] != allowed.tolist():
        raise ValueError("The evaluated actions do not match the held labels")
    targets = data["label"]
    held = data["held"].astype(bool)
    boundary = SLOT_CHOICES ** 2
    battle = targets < boundary
    slots = np.stack((targets // SLOT_CHOICES, targets % SLOT_CHOICES), axis=-1)
    has_switch = ((slots >= 20) & (slots < 26)).any(axis=-1)
    slices = {"all": held, "preview": held & ~battle, "battle": held & battle,
              "battle_with_switch": held & battle & has_switch,
              "battle_without_switch": held & battle & ~has_switch}
    selected = np.flatnonzero(held)
    tensors = {name: torch.as_tensor(data[name][selected], device=device, dtype=dtype)
               for name, dtype in (("obs", torch.float32), ("mask", torch.bool),
                                   ("label", torch.long), ("result", torch.float32))}
    return {name: pikapro_imitation.assess(model, tensors, torch.as_tensor(np.flatnonzero(mask[selected]), device=device), 384)
            for name, mask in slices.items() if mask.any()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new held-out diagnostic path")
    torch.set_num_threads(1)
    cards = read(CATALOG)
    pikapro, _ = pikapro_imitation.native_runtime(args)
    space = pikapro.ActionSpace("gen9vgc")
    policy_ids = pikapro_selfplay.shared_actions(space)
    individual = [i for i in range(space.slot_size) if not space.decode_slot(i).gimmick]
    cartesian = [a * space.slot_size + b for a in individual for b in individual]
    if len(individual) != SLOT_CHOICES or policy_ids[:SLOT_CHOICES**2].tolist() != cartesian:
        raise ValueError("The native joint indexing is incompatible with the policy head")
    _, models = pikapro_matches.load(args, args.checkpoint, cards)
    files = [Path(__file__), Path(pikapro_matches.__file__), Path(pikapro_imitation.__file__).with_name("pikapro_entities.py")]
    files.extend(file for model in args.checkpoint for file in (model, model.parent / "config.json"))
    files.extend(folder / name for folder in args.data for name in ("registration.json", "completed.json"))
    lock = {str(path): digest(path) for path in files}
    start, rows = perf_counter(), {}
    for path in args.data:
        manifest, values = pikapro_imitation.load_data(path)
        rows[str(path)] = {}
        for checkpoint, (model, allowed, mode, typing) in zip(args.checkpoint, models, strict=True):
            if mode != "legacy" or typing != "legacy" or not np.array_equal(allowed, policy_ids):
                raise ValueError(f"Expected a basic course checkpoint at {checkpoint}")
            if read(checkpoint.parent / "config.json").get("architecture") not in ENTITY_MODELS:
                raise ValueError("Use one of the matched entity policy architectures")
            rows[str(path)][str(checkpoint)] = audit(model, allowed, values, manifest, args.device)
    if any(digest(Path(path)) != checksum for path, checksum in lock.items()):
        raise RuntimeError("A checkpoint or dataset changed during held evaluation")
    save(args.output, {"results": rows, "inputs": lock, "joint_slots": individual, "joint_choices": len(cartesian),
         "phase": "label index distinguishes preview and battle", "seconds": perf_counter() - start, "api_cost_usd": 0})
    print(rows, flush=True)


if __name__ == "__main__":
    main()
