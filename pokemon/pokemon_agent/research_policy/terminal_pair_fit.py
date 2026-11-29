"""Train the value head to make relative predictions between legal actions."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from ..battle_league import configure_torch, load_model
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from .terminal_fit import panel
from .terminal_gate_audit import digest, model_identity


def comparisons(q, labels):
    rates, places = labels.topk(3, dim=1)
    if (rates < 0).any():
        raise ValueError("Relative training requires three scored actions per position")
    values = q.float().gather(1, places)
    left, right = (0, 0, 1), (1, 2, 2)
    return values[:, left] - values[:, right], rates[:, left] - rates[:, right]


def objective(model, anchor, batch):
    *features, labels, _ = batch
    logits, q, _ = model(*features)
    with torch.no_grad():
        old, _, _ = anchor(*features)
    prediction, actual = comparisons(q, labels)
    relative = F.binary_cross_entropy_with_logits(prediction, .5 + .5 * actual)
    rated = labels >= 0
    absolute = F.binary_cross_entropy_with_logits(q.float()[rated], labels[rated])
    policy_lock = F.kl_div(logits.float().log_softmax(1), old.float().softmax(1), reduction="batchmean")
    return relative + .20 * absolute + .65 * policy_lock


@torch.inference_mode()
def metrics(model, data):
    differences, errors, calibration = [], [], []
    for *features, labels, _ in zip(*(field.split(192) for field in data), strict=True):
        _, q, _ = model(*features)
        prediction, actual = comparisons(q, labels)
        deltas = actual - (2 * prediction.sigmoid() - 1)
        errors.append(deltas.square())
        differences.append((prediction * actual > 0)[actual != 0])
        rated = labels >= 0
        calibration.append((q.sigmoid()[rated] - labels[rated]).square())
    return {"paired_rmse": torch.cat(errors).mean().sqrt().item(),
            "pair_direction_accuracy": torch.cat(differences).float().mean().item(),
            "absolute_brier": torch.cat(calibration).mean().item()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panels", nargs="+", type=Path, required=True)
    cli.add_argument("--parent", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=32)
    args = cli.parse_args()
    if args.output.exists() or args.epochs < 1:
        cli.error("Use a fresh output and a positive epoch count")
    pools = set()
    for path in args.panels:
        enrolled = read(path / "pools.json")["pools"].values()
        if not pools.isdisjoint(enrolled):
            raise ValueError("Panel training card pools overlap")
        pools.update(enrolled)
    configure_torch()
    torch.manual_seed(48753201)
    torch.set_float32_matmul_precision("high")
    cards = read(CATALOG)
    device = torch.device("cuda")
    model = load_model(args.parent, cards).to(device)
    anchor = load_model(args.parent, cards).to(device)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(("actions.", "read.", "rank.")))
    data, identities = zip(*(panel(path, cards, device, model.history_steps) for path in args.panels), strict=True)
    train, held = [tuple(torch.cat(fields) for fields in zip(*(result[i] for result in data), strict=True))
                   for i in range(2)]
    registration = {"panels": dict(zip(map(str, args.panels), identities, strict=True)),
                    "parent": model_identity(args.parent), "source": digest(Path(__file__)),
                    "params": sum(p.numel() for p in model.parameters()),
                    "trained_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "train_positions": len(train[0]), "held_positions": len(held[0])}
    save(args.output / "registration.json", registration)
    save(args.output / "config.json", read(args.parent / "config.json"))
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.00016, weight_decay=.10)
    started = perf_counter()
    initial, epochs, updates, best, best_epoch = metrics(model, held), [], 0, float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        for order in torch.randperm(len(train[0]), device=device).split(128):
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = objective(model, anchor, [column[order] for column in train])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            optim.step()
            updates += 1
        row = dict(epoch=epoch, **metrics(model, held))
        epochs.append(row)
        score = row["paired_rmse"] + .25 * row["absolute_brier"]
        if score < best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), args.output / "state_dict.pt")
            torch.save(optim.state_dict(), args.output / "optimizer.pt")
        if epoch - best_epoch >= 7:
            break
    save(args.output / "training.json", {"initial": initial, "epochs": epochs, "selected_epoch": best_epoch,
         "updates": updates, "fit_seconds": perf_counter() - started, "peak_cuda_bytes": torch.cuda.max_memory_allocated()})
    print({"initial": initial, "selected": epochs[best_epoch - 1], "updates": updates}, flush=True)


if __name__ == "__main__":
    main()
