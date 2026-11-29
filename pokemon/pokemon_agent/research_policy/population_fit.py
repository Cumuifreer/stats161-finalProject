"""Fit action priors that preserve benefits under multiple continuation policies."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..battle_league import configure_torch, load_model, make_batch
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..sim import fingerprint
from .population_panel import FIELDS, OWN_STYLES, TREATMENTS
from .terminal_gate_audit import digest, estimate, model_identity


GATE = .08
PAIR_LEFT, PAIR_RIGHT = (0, 0, 1), (1, 2, 2)


def load_panel(root, cards, device, history_steps):
    registration = root / "pools.json"
    lock, complete = read(registration), read(root / "completed.json")
    if (lock["catalog"] != fingerprint(cards) or tuple(lock["continuations"]) != OWN_STYLES
            or tuple(lock["treatments"]) != TREATMENTS or complete["counts"]["games"] != 2 * len(lock["pools"])):
        raise ValueError("Expected a completed two-policy terminal corpus")
    train, held, digests, seen = [], [], {}, set()
    for path in sorted(root.glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in FIELDS}
        digests[path.name] = digest(path)
        roots = arrays["root"] // 4
        pool_ids = set(map(int, roots))
        if not seen.isdisjoint(pool_ids) or any(str(pool) not in lock["pools"] for pool in pool_ids):
            raise ValueError("Panel shards must contain disjoint registered pools")
        seen.update(pool_ids)
        draws = arrays["terminal_draws"]
        if draws.shape[-1] != lock["draws"] or not np.allclose(draws.mean(axis=-1), arrays["branches"]):
            raise ValueError("The recorded branch means and continuations differ")
        legal = (draws >= 0).all(axis=-1)
        if (legal & ~arrays["legal"]).any():
            raise ValueError("The corpus contains outcomes for a masked action")
        reviewed = (legal.sum(axis=1) == 3) & legal[np.arange(len(roots)), arrays["behavior"]]
        held_pool = np.asarray([int(lock["pools"][str(pool)][:8], 16) % 7 == 0 for pool in roots])
        features = make_batch(arrays, torch.device("cpu"), history_steps)[:-4]
        for out, sample in ((train, reviewed & ~held_pool), (held, reviewed & held_pool)):
            mask = torch.from_numpy(sample)
            out.append((*[field[mask] for field in features],
                        torch.from_numpy(draws[sample]), torch.from_numpy(arrays["behavior"][sample]),
                        torch.from_numpy(roots[sample]), torch.from_numpy(arrays["rival"][sample])))
    if seen != set(map(int, lock["pools"])):
        raise ValueError("Some registered pools are missing")
    table = [tuple(torch.cat(columns).to(device) for columns in zip(*side, strict=True)) for side in (train, held)]
    if not all(len(rows[0]) for rows in table):
        raise ValueError("Both by-pool train and development splits are required")
    return table, {"registration": digest(registration), "completed": digest(root / "completed.json"), "shards": digests}


def directed_pairs(q, draws):
    support = (draws >= 0).all(-1)
    indices = support.long().topk(3, dim=1).indices
    selected = draws.gather(1, indices.unsqueeze(-1).expand(-1, -1, draws.size(-1)))
    outcomes = selected[:, PAIR_LEFT] - selected[:, PAIR_RIGHT]
    two_styles = torch.stack((outcomes[..., ::2].mean(-1), outcomes[..., 1::2].mean(-1)), dim=-1)
    low, high = two_styles.amin(-1), two_styles.amax(-1)
    robust = torch.where(low > 0, low, torch.minimum(high, torch.zeros_like(high)))
    values = q.float().gather(1, indices)
    delta = values[:, PAIR_LEFT] - values[:, PAIR_RIGHT]
    return delta, robust, support


def loss(model, parent, sample):
    *features, draws, _, _, _ = sample
    logits, q, value = model(*features)
    with torch.no_grad():
        old, _, old_value = parent(*features)
    pair, robust, support = directed_pairs(q, draws)
    target = .5 + .5 * robust
    absolute = F.binary_cross_entropy_with_logits(q.float()[support], draws.mean(-1)[support])
    prior = F.kl_div(logits.float().log_softmax(1), old.float().softmax(1), reduction="batchmean")
    board_value = F.mse_loss(value.float().sigmoid(), old_value.float().sigmoid())
    relative = F.binary_cross_entropy_with_logits(pair, target, reduction="none")
    return (relative * (1. + 2 * robust.abs())).mean() + .25 * absolute + .75 * prior + .20 * board_value


@torch.inference_mode()
def report(model, table, *, details=False):
    paired, absolute, shifts = [], [], []
    for *features, draws, behavior, roots, rivals in zip(*(column.split(192) for column in table), strict=True):
        _, q, _ = model(*features)
        pair, robust, support = directed_pairs(q, draws)
        paired.append((torch.tanh(pair * .5) - robust).square().detach().cpu())
        absolute.append((q.sigmoid()[support] - draws.mean(-1)[support]).square().detach().cpu())
        reference = draws.gather(1, behavior[:, None, None].long().expand(-1, 1, draws.size(-1))).squeeze(1)
        proposed = q.masked_fill(~support, -torch.inf).argmax(1)
        action = draws.gather(1, proposed[:, None, None].expand(-1, 1, draws.size(-1))).squeeze(1)
        confidence = torch.tanh((q.gather(1, proposed[:, None]) - q.gather(1, behavior[:, None].long())) / 2)
        shifts.append((roots.cpu(), rivals.cpu(), confidence.squeeze(1).cpu(), (action - reference).cpu()))
    pools, rivals, confidence, shifts = (torch.cat(columns).numpy()
                                          for columns in zip(*shifts, strict=True))
    changed = confidence >= GATE
    effect = (shifts.mean(axis=1) * changed).mean()
    result = {"paired_robust_rmse": torch.cat(paired).mean().sqrt().item(),
              "absolute_brier": torch.cat(absolute).mean().item(),
              "development_policy_effect": float(effect), "changes": int(changed.sum())}
    if details:
        result["pooled"] = estimate(pools, shifts, changed)
        result["opponents"] = {rival: estimate(pools[mask], shifts[mask], changed[mask])
                               for index, rival in enumerate(TREATMENTS) if (mask := rivals == index).any()}
        result["continuations"] = {style: estimate(pools, shifts[:, i::len(OWN_STYLES)], changed)
                                   for i, style in enumerate(OWN_STYLES)}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel", type=Path, required=True)
    cli.add_argument("--parent", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=28)
    args = cli.parse_args()
    if args.output.exists() or args.epochs < 1:
        cli.error("Use a fresh checkpoint directory and a positive epoch count")
    configure_torch()
    torch.manual_seed(48755609)
    torch.set_float32_matmul_precision("high")
    cards, device = read(CATALOG), torch.device("cuda")
    model = load_model(args.parent, cards).to(device)
    parent = load_model(args.parent, cards).to(device)
    (train, held), corpus = load_panel(args.panel, cards, device, model.history_steps)
    params = sum(p.numel() for p in model.parameters())
    save(args.output / "registration.json", {"parent": model_identity(args.parent),
         "source": digest(Path(__file__)), "panel": corpus, "parameters": params,
         "train_positions": len(train[0]), "held_positions": len(held[0]), "gate": GATE})
    save(args.output / "config.json", read(args.parent / "config.json"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00006, weight_decay=.08)
    started = perf_counter()
    initial, epochs, best, updates, selected = report(parent, held, details=True), [], float("inf"), 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(len(train[0]), device=device).split(128):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cost = loss(model, parent, [field[indices] for field in train])
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            optimizer.step()
            updates += 1
        row = {"epoch": epoch, **report(model.eval(), held)}
        epochs.append(row)
        score = row["paired_robust_rmse"] + .3 * row["absolute_brier"] - row["development_policy_effect"]
        if score < best:
            best, selected = score, epoch
            torch.save(model.state_dict(), args.output / "state_dict.pt")
            torch.save(optimizer.state_dict(), args.output / "optimizer.pt")
            print(row, flush=True)
        if epoch >= selected + 7:
            break
    trained = load_model(args.output, cards).to(device)
    save(args.output / "training.json", {"baseline": initial, "candidate": report(trained, held, details=True),
         "epochs": epochs, "selected_epoch": selected, "optimizer_steps": updates,
         "cuda_peak_bytes": torch.cuda.max_memory_allocated(), "fit_seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
