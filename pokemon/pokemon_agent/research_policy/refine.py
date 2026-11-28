"""Refine action heads on deeper public-search labels while anchoring the broad replay."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from ..battle_league import configure_torch, load_model
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from .reanalysis import assess, losses, replay


def loops(data, steps, device):
    visited = torch.randint(len(data[0]), (steps * 192,), device=device)
    return ([field[index] for field in data] for index in visited.split(192))


def criterion(metrics):
    return metrics["teacher_nll"] + .65*metrics["search_regret"] + .4*metrics["chosen_q_nll"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True, nargs=2)
    cli.add_argument("--parent", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=16)
    args = cli.parse_args()
    if args.output.exists() or args.epochs < 1:
        cli.error("Use a fresh checkpoint and positive training length")
    configure_torch()
    torch.manual_seed(982158)
    torch.set_float32_matmul_precision("high")
    cards = read(CATALOG)
    device = torch.device("cuda")
    model = load_model(args.parent,cards).to(device)
    teacher = load_model(args.parent,cards).to(device)
    first, second = [set(read(path/"pools.json")["pools"].values()) for path in args.data]
    if first & second:
        raise ValueError("Mixed panels must be pool-disjoint")
    panels, manifests = zip(*(replay(path,cards,device,model.history_steps) for path in args.data),strict=True)
    training, held = zip(*panels,strict=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(("actions.","read.","rank.")))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.00014, weight_decay=.085, fused=True)
    save(args.output/"config.json",read(args.parent/"config.json"))
    initial = [assess(model, data) for data in held]
    print(dict(initial=initial), flush=True)
    best, epoch_best, report, updates = float("inf"), 0, [], 0
    began = perf_counter()
    steps = max(10,(len(training[1][0])+191)//192)*2
    for epoch in range(1,args.epochs+1):
        model.train()
        for broader,stronger in zip(*(loops(data,steps,device) for data in training),strict=True):
            features = broader[:-6]
            with torch.no_grad():
                target,_,_ = teacher(*features)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits,_,_ = model(*features)
                anchor = F.kl_div(logits.float().log_softmax(dim=1),target.float().softmax(dim=1),reduction="batchmean")
                error = .36*losses(model,broader) + .64*losses(model,stronger) + .42*anchor
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.2)
            optimizer.step()
            updates += 1
        metrics = [assess(model,data) for data in held]
        quality = .35*criterion(metrics[0])+.65*criterion(metrics[1])
        report.append(dict(epoch=epoch,populations=metrics,quality=quality))
        print(report[-1],flush=True)
        if quality < best:
            best,epoch_best=quality,epoch
            torch.save(model.state_dict(),args.output/"state_dict.pt")
            torch.save(optimizer.state_dict(),args.output/"optimizer.pt")
        if epoch-epoch_best>=5:
            break
    save(args.output/"training.json",dict(initial=initial,epochs=report,best_epoch=epoch_best,
        optimizer_steps=updates,seconds=perf_counter()-began,trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        manifest=manifests,parent_sha256=sha256((args.parent/"state_dict.pt").read_bytes()).hexdigest()))


if __name__=="__main__":
    main()
