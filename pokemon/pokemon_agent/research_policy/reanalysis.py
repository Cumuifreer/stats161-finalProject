"""Continue outcome learning with soft targets from measured public search choices."""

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
from .search_selfplay import FIELDS


def replay(path, cards, device, history):
    manifest = read(path / "pools.json")
    complete = read(path / "completed.json")
    if manifest["catalog"] != fingerprint(cards) or complete["counts"]["games"] != 2 * len(manifest["pools"]):
        raise ValueError("Require completed public-search trajectories on the active catalog")
    parts, hashes = [], {}
    for shard in sorted(path.glob("*.npz")):
        with np.load(shard, allow_pickle=False) as source:
            parts.append({key: source[key] for key in FIELDS})
        hashes[shard.name] = sha256(shard.read_bytes()).hexdigest()
    rows = {field: np.concatenate([part[field] for part in parts]) for field in FIELDS}
    is_held = np.asarray([int(manifest["pools"][str(root // 4)][:8], 16) % 9 == 0 for root in rows["root"]])
    if not is_held.any() or is_held.all():
        raise ValueError("The teacher population must contain a pool-disjoint validation split")
    result = []
    for partition in (~is_held, is_held):
        data = {key: value[partition] for key, value in rows.items()}
        tensors = make_batch(data, device, history)
        result.append((*tensors, torch.from_numpy(data["search"]).to(device), torch.from_numpy(data["scored"]).to(device)))
    return result, dict(manifest_sha256=sha256((path/"pools.json").read_bytes()).hexdigest(), shards=hashes, **complete)


def losses(model, packet):
    *features, teacher, played, outcome, _, search, support = packet
    logits, q, value = model(*features)
    logits, q, value = logits.float(), q.float(), value.float()
    reviewed = support.sum(1) > 1
    weight = reviewed.to(dtype=outcome.dtype) / reviewed.sum().clamp_min(1)
    predicted = logits.masked_fill(~support, -1e5).log_softmax(dim=1)
    target = (search / .42).masked_fill(~support, -1e5).softmax(dim=1)
    soft = -(predicted * target).sum(1)
    mean = (q * support).sum(1, keepdim=True) / support.sum(1, keepdim=True).clamp_min(1)
    target_mean = (search * support).sum(1, keepdim=True) / support.sum(1, keepdim=True).clamp_min(1)
    margin = F.smooth_l1_loss(q - mean, (.70 * (search - target_mean)).clamp(-1.8, 1.8), reduction="none")
    margin = (margin * support).sum(1) / support.sum(1).clamp_min(1)
    return (F.cross_entropy(logits, teacher) + .65 * (soft * weight).sum() + .52 * (margin * weight).sum()
            + .34 * F.binary_cross_entropy_with_logits(value, outcome)
            + .32 * F.binary_cross_entropy_with_logits(q.gather(1, played[:, None]).squeeze(1), outcome))


@torch.inference_mode()
def assess(model, data):
    model.eval()
    total = torch.zeros(6, device=data[0].device)
    for block in zip(*(field.split(256) for field in data), strict=True):
        *features, teacher, played, outcome, _, search, support = block
        logits, q, value = model(*features)
        chosen = (logits + .8 * q.sigmoid()).argmax(1)
        checked = support.sum(1) > 1
        tested = (logits + .8 * q.sigmoid()).masked_fill(~support, -torch.inf).argmax(1)
        regret = search.masked_fill(~support, -1e5).max(1).values - search.gather(1, tested[:, None]).squeeze(1)
        total += torch.stack((F.cross_entropy(logits, teacher, reduction="sum"), (chosen == teacher).sum(),
                              F.binary_cross_entropy_with_logits(value, outcome, reduction="sum"),
                              F.binary_cross_entropy_with_logits(q.gather(1, played[:, None]).squeeze(1), outcome, reduction="sum"),
                              regret[checked].sum(), checked.sum()))
    nll, top1, value, q = (total[:4]/len(data[0])).tolist()
    return dict(teacher_nll=nll, teacher_top1=top1, value_nll=value, chosen_q_nll=q,
                search_regret=float(total[4]/total[5].clamp_min(1)), reviewed=int(total[5]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--parent", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=18)
    args = cli.parse_args()
    if args.output.exists() or args.epochs < 1:
        cli.error("Use a fresh destination and a positive training length")
    configure_torch()
    torch.manual_seed(982155)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    cards = read(CATALOG)
    model = load_model(args.parent, cards).to(device)
    (train, validation), sources = replay(args.data, cards, device, model.history_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00009, weight_decay=.08, fused=True)
    save(args.output / "config.json", read(args.parent/"config.json"))
    initial = assess(model, validation)
    print(dict(initial=initial, train=len(train[0]), held=len(validation[0])), flush=True)
    best, best_epoch, steps, history = float("inf"), 0, 0, []
    began = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for index in torch.randperm(len(train[0]), device=device).split(256):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = losses(model, [field[index] for field in train])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            steps += 1
        metrics = dict(epoch=epoch, **assess(model, validation))
        history.append(metrics)
        print(metrics, flush=True)
        score = metrics["teacher_nll"] + .65*metrics["search_regret"] + .35*metrics["chosen_q_nll"]
        if score < best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), args.output/"state_dict.pt")
            torch.save(optimizer.state_dict(), args.output/"optimizer.pt")
        if epoch - best_epoch >= 5:
            break
    save(args.output / "training.json", dict(initial=initial, epochs=history, best_epoch=best_epoch,
        optimizer_steps=steps, device=torch.cuda.get_device_name(), seconds=perf_counter()-began,
        cuda_peak_bytes=torch.cuda.max_memory_allocated(), samples=len(train[0]), held=len(validation[0]),
        parent_sha256=sha256((args.parent/"state_dict.pt").read_bytes()).hexdigest(), data=sources))


if __name__ == "__main__":
    main()
