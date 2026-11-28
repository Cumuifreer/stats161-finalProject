"""Train action and value heads on paired terminal outcomes."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..battle_league import configure_torch, load_model, make_batch
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..sim import fingerprint
from .terminal_panel import FIELDS, TREATMENTS


def panel(path, cards, device, steps):
    manifest = read(path / "pools.json")
    completed = read(path / "completed.json")
    if manifest["catalog"] != fingerprint(cards) or completed["counts"]["games"] != 2 * len(manifest["pools"]):
        raise ValueError("The complete terminal panel and matching card catalog are required")
    shards, digests = [], {}
    for shard in sorted(path.glob("*.npz")):
        with np.load(shard, allow_pickle=False) as source:
            shards.append({field: source[field] for field in FIELDS})
        digests[shard.name] = sha256(shard.read_bytes()).hexdigest()
    rows = {field: np.concatenate([shard[field] for shard in shards]) for field in FIELDS}
    stored, draws = rows["branches"], rows["terminal_draws"]
    if not np.allclose(stored, draws.mean(axis=-1)):
        raise ValueError("Terminal means differ from their recorded paired draws")
    reviewed = (stored >= 0).sum(1) >= 2
    holdout = np.asarray([int(manifest["pools"][str(root // 4)][:8], 16) % 8 == 0 for root in rows["root"]])
    if not (reviewed & holdout).any() or not (reviewed & ~holdout).any():
        raise ValueError("Both train and holdout require verified branches")
    features = make_batch(rows, device, steps)[:-4]
    panels = []
    for indices in (reviewed & ~holdout, reviewed & holdout):
        mask = torch.from_numpy(indices).to(device)
        panels.append((*[field[mask] for field in features],
                       torch.from_numpy(stored[indices]).to(device),
                       torch.from_numpy(rows["rival"][indices]).to(device)))
    return panels, dict(registration=sha256((path / "pools.json").read_bytes()).hexdigest(), shards=digests)


def objective(model, anchor, batch):
    *features, labels, _ = batch
    support = labels >= 0
    importance = support.float() / support.sum(1, keepdim=True)
    with torch.no_grad():
        old, _, _ = anchor(*features)
    logits, values, _ = model(*features)
    logits, values, old = logits.float(), values.float(), old.float()
    value_loss = (F.binary_cross_entropy_with_logits(values, labels.clamp_min(0), reduction="none")
                  * importance).sum(1).mean()
    estimate = values.sigmoid()
    error = estimate - labels.clamp_min(0)
    centered = error - (error * importance).sum(1, keepdim=True)
    relative_loss = (centered.square() * importance).sum(1).mean()
    log_policy = logits.masked_fill(~support, -1e4).log_softmax(1)
    target = (labels / .24).masked_fill(~support, -1e4).softmax(1)
    imitation = -(log_policy * target).sum(1).mean()
    anchored = F.kl_div(logits.log_softmax(1), old.softmax(1), reduction="batchmean")
    return value_loss + 2.0 * relative_loss + .42 * imitation + .55 * anchored


@torch.inference_mode()
def evaluate(model, data):
    rows = []
    for batch in zip(*(field.split(192) for field in data), strict=True):
        *features, labels, rival = batch
        policy, q, _ = model(*features)
        support = labels >= 0
        maximum = labels.max(1).values
        proposed = (policy + .8 * q.sigmoid()).masked_fill(~support, -torch.inf).argmax(1)
        value_choice = q.masked_fill(~support, -torch.inf).argmax(1)
        chosen = labels.gather(1, proposed[:, None]).squeeze(1)
        q_chosen = labels.gather(1, value_choice[:, None]).squeeze(1)
        squared_error = (((q.sigmoid() - labels.clamp_min(0)).square() * support).sum(1) / support.sum(1))
        rows.append(torch.stack((maximum - chosen, maximum - q_chosen, squared_error, rival)))
    measurements = torch.cat(rows, dim=1)

    def recording(result):
        return dict(positions=result.shape[1], proposal_regret=result[0].mean().item(),
                    value_regret=result[1].mean().item(), brier=result[2].mean().item())

    return {"all": recording(measurements), **{
        name: recording(measurements[:, measurements[3] == index])
        for index, name in enumerate(TREATMENTS) if (measurements[3] == index).any()}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--parent", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=24)
    args = cli.parse_args()
    if args.output.exists() or args.epochs < 1:
        cli.error("Use a fresh output and a positive epoch count")
    configure_torch()
    torch.manual_seed(982175)
    torch.set_float32_matmul_precision("high")
    cards = read(CATALOG)
    device = torch.device("cuda")
    model = load_model(args.parent, cards).to(device)
    anchor = load_model(args.parent, cards).to(device)
    (train, held), data = panel(args.data, cards, device, model.history_steps)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(("actions.", "read.", "rank.")))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.00009, weight_decay=.10)
    save(args.output / "config.json", read(args.parent / "config.json"))
    before = evaluate(model, held)
    print({"before": before, "train": len(train[0])}, flush=True)
    epochs, best, best_epoch, updates = [], float("inf"), 0, 0
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        for order in torch.randperm(len(train[0]), device=device).split(128):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = objective(model, anchor, [field[order] for field in train])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            optimizer.step()
            updates += 1
        report = evaluate(model, held)
        aggregate = report["all"]
        score = aggregate["proposal_regret"] + .40 * aggregate["value_regret"] + .50 * aggregate["brier"]
        epochs.append({"epoch": epoch, "score": score, **report})
        print({"epoch": epoch, **aggregate}, flush=True)
        if score < best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), args.output / "state_dict.pt")
            torch.save(optimizer.state_dict(), args.output / "optimizer.pt")
        if epoch - best_epoch >= 5:
            break
    save(args.output / "training.json", dict(initial=before, epochs=epochs, best_epoch=best_epoch,
         training_positions=len(train[0]), optimizer_steps=updates, seconds=perf_counter()-started,
         parent_sha256=sha256((args.parent / "state_dict.pt").read_bytes()).hexdigest(), data=data,
         cuda_peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    main()
