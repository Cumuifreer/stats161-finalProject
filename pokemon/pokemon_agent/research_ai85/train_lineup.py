"""Learn a larger lineup value from distinct historical simulation populations."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from ..battle_league import configure_torch
from ..draft_league import read, save
from ..research_learn80 import preview_population as population
from ..research_learn80.preview_outcome import PreviewOutcome


def evaluate(model, validation, shapes):
    return [population.assess(model.eval(), rows, shape=shape) for rows, shape in zip(validation, shapes, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=44)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Use a fresh checkpoint directory and a positive epoch count")
    configure_torch()
    torch.manual_seed(845609)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    shapes = [(4, 2), (4, 3)]
    config = read(args.teacher / "config.json")
    data = []
    sources = []
    seen = set()
    for root, shape in zip(args.data, shapes, strict=True):
        manifest = read(root / "pools.json")
        pools = set(manifest["pools"].values())
        if manifest["catalog"] != config["catalog"] or pools & seen:
            raise ValueError("Training populations must be separate pools from the same catalog")
        seen.update(pools)
        paths = sorted(root.glob("*.npz"))
        data.append(population.group(paths, root, device, shape=shape))
        sources.append(dict(pools=len(pools), counts=read(root / "completed.json")["counts"],
                            manifest_sha256=sha256((root / "pools.json").read_bytes()).hexdigest()))
    teacher_path = args.teacher / "state_dict.pt"
    teacher = PreviewOutcome(**config["network"]).to(device)
    teacher.load_state_dict(torch.load(teacher_path, map_location=device, weights_only=True))
    teacher.eval()
    network = dict(config["network"], hidden=256, depth=4)
    model = PreviewOutcome(**network).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00024, weight_decay=.055, fused=True)
    training, validation = zip(*data, strict=True)
    initial = evaluate(teacher, validation, shapes)
    print(dict(teacher=initial), flush=True)
    teacher_labels = []
    with torch.inference_mode():
        for rows, shape in zip(training, shapes, strict=True):
            indices = torch.arange(len(rows[0]), device=device).split(128)
            teacher_labels.append(torch.cat([logit.sigmoid() for logit, _ in population.run(teacher, rows, indices, shape=shape)]))
    save(args.output / "config.json", dict(network=network, catalog=config["catalog"], sources=sources,
                                         teacher_sha256=sha256(teacher_path.read_bytes()).hexdigest()))
    history, best, best_epoch, updates = [], float("inf"), 0, 0
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for rows, shape, teacher_target in zip(training, shapes, teacher_labels, strict=True):
            for index in torch.randperm(len(rows[0]), device=device).split(64):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    (prediction, outcome), = population.run(model, rows, [index], shape=shape)
                    prediction = prediction.float()
                    target = torch.lerp(outcome, teacher_target[index], .20)
                    goal = (outcome.mean(2) / .20).softmax(dim=1)
                    ranking = -(goal * (prediction.mean(2) / .90).log_softmax(dim=1)).sum(1).mean()
                    loss = F.binary_cross_entropy_with_logits(prediction, target) + .22 * ranking
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                optimizer.step()
                updates += 1
        metrics = evaluate(model, validation, shapes)
        quality = sum(score["nll"] - .35 * score["lineup_gain"] for score in metrics)
        history.append(dict(epoch=epoch, quality=quality, populations=metrics))
        print(history[-1], flush=True)
        if quality < best:
            best, best_epoch = quality, epoch
            torch.save(model.state_dict(), args.output / "state_dict.pt")
        if epoch - best_epoch >= 12:
            break
    save(args.output / "training.json", dict(teacher=initial, history=history, best_epoch=best_epoch, updates=updates,
                                            train_pools=[len(rows[0]) for rows in training],
                                            held_pools=[len(rows[0]) for rows in validation],
                                            seconds=perf_counter()-started, gpu=torch.cuda.get_device_name(),
                                            parameters=sum(parameter.numel() for parameter in model.parameters())))


if __name__ == "__main__":
    main()
