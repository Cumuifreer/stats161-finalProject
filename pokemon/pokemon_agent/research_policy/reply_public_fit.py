"""Adapt a joint-reply network to the distribution of reconstructed public menus."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from .joint_reply_net import JointReplyNetwork
from .terminal_gate_audit import digest


class PublicMenus:
    def __init__(self, base, cohorts, device):
        self.pools, self.opponents, self.inputs, self.coverage = {}, {}, {}, {}
        self.roots, self.folds = [], []
        world_edges, action_edges = [0], [0]
        parts = defaultdict(list)
        for cohort in cohorts:
            folder = base / (cohort["name"] + "-menus")
            reg_file, completed_file = folder / "registration.json", folder / "completed.json"
            reg, done = read(reg_file), read(completed_file)
            if (reg["opponent"] != cohort["opponent"] or reg["fold"] != cohort["fold"]
                    or set(map(int, reg["pools"])) != set(range(cohort["seed"], cohort["seed"] + cohort["pools"]))
                    or not set(reg["pools"].values()).isdisjoint(self.pools.values())
                    or set(reg["validation_roots"]) != set(range(cohort["seed"] + cohort["pools"] - cohort["validation"],
                                                                  cohort["seed"] + cohort["pools"]))):
                raise ValueError("A public menu cohort differs from its independent pool registration")
            self.inputs.update({str(path): digest(path) for path in (reg_file, completed_file)})
            self.pools.update({int(root): key for root, key in reg["pools"].items()})
            self.opponents.update({int(root): reg["opponent"] for root in reg["pools"]})
            self.coverage[reg["opponent"]] = done["counts"] | {
                "wall_seconds": done["wall_seconds"], "original_games": done["original_games"]}
            validation = set(reg["validation_roots"])
            fold = np.int8(2 if reg["fold"] == "held" else 0)
            for name, facts in sorted(done["files"].items()):
                path = folder / name
                signature = digest(path)
                if signature != facts["sha256"]:
                    raise ValueError(f"A public menu shard changed at {path}")
                self.inputs[str(path)] = signature
                with np.load(path, allow_pickle=False) as records:
                    roots, edges, menus = (records[k] for k in ("roots", "world_edges", "action_edges"))
                    targets, weights = records["target"], records["weight"]
                    if (len(roots) != facts["rows"] or len(targets) != facts["worlds"]
                            or len(edges) != len(roots) + 1 or len(menus) != len(targets) + 1
                            or not 0 == edges[0] == menus[0] or edges[-1] != len(targets)
                            or menus[-1] != facts["actions"] or not np.isin(np.diff(edges), (1, 2)).all()
                            or np.any(np.diff(menus) < 1) or np.any(targets < -1) or np.any(targets >= np.diff(menus))
                            or len(weights) != len(targets) or not np.all(np.isfinite(weights) & (weights > 0))):
                        raise ValueError("Public menus and target columns are inconsistent")
                    self.roots.extend(roots.tolist())
                    self.folds.extend(1 if root in validation else fold for root in roots)
                    world_edges.extend((world_edges[-1] + edges[1:]).tolist())
                    action_edges.extend((action_edges[-1] + menus[1:]).tolist())
                    for col in ("state", "action", "weight", "prior", "target", "original"):
                        parts[col].append(records[col])
        self.worlds, self.menu = np.asarray(world_edges), np.asarray(action_edges)
        self.roots, self.folds = np.asarray(self.roots), np.asarray(self.folds)
        self.data = {key: torch.as_tensor(np.concatenate(values), device=device) for key, values in parts.items()}
        self.device = device

    def batch(self, indices):
        first, last = self.worlds[indices], self.worlds[indices + 1]
        second = last - first == 2
        worlds = np.column_stack((first, first + second)).reshape(-1)
        counts = self.menu[worlds + 1] - self.menu[worlds]
        tensor = lambda value: torch.as_tensor(value, device=self.device)
        w, low, size = (tensor(part) for part in (worlds, self.menu[worlds], counts))
        legal = torch.arange(int(counts.max()), device=self.device)[None] < size[:, None]
        column = low[:, None] + torch.arange(legal.shape[1], device=self.device)[None].masked_fill(~legal, 0)
        weight = self.data["weight"][w].view(-1, 2) * tensor(np.column_stack((np.ones(len(first), dtype=bool), second)))
        return {"state": self.data["state"][w].float(), "action": self.data["action"][column].float(),
                "weight": weight / weight.sum(dim=1, keepdim=True), "prior": self.data["prior"][column].masked_fill(~legal, 0.),
                "target": self.data["target"][w].long(), "original": self.data["original"][w].long(),
                "legal": legal, "counts": size}


def choice_likelihood(probs, batch, smoothing):
    target = batch["target"]
    values = probs.gather(1, target.clamp_min(0)[:, None]).squeeze(1)
    mixed = ((1 - smoothing) * values + smoothing / batch["counts"]) * (target >= 0)
    return (mixed.view(-1, 2) * batch["weight"]).sum(1).clamp_min(1e-12)


def mixed_distribution(net, batch, share, *, amp=False):
    with torch.autocast(device_type=batch["state"].device.type, dtype=torch.bfloat16, enabled=amp):
        result = net(batch["state"], batch["action"])
    probability = result.float().masked_fill(~batch["legal"], -torch.inf).softmax(1)
    return batch["prior"] * (1 - share) + probability * share


def coverage(menu, batch, width):
    hits = menu[:, :width].eq(batch["target"][:, None]).any(1) & batch["target"].ge(0)
    return (hits.view(-1, 2) & batch["weight"].gt(0.)).any(1)


@torch.inference_mode()
def metrics(net, corpus, rows, design):
    output = defaultdict(list)
    for indices in np.array_split(rows, (len(rows) + 47) // 48):
        batch = corpus.batch(indices)
        base = batch["prior"]
        order = batch["original"]
        if net is None:
            mixed, chosen = base, order
        else:
            mixed = mixed_distribution(net, batch, design["learned_share"])
            chosen = mixed.masked_fill(~batch["legal"], -torch.inf).argsort(dim=1, descending=True, stable=True)
        table = {"nll": -choice_likelihood(mixed, batch, design["smoothing"]).log(),
                 **{f"top{width}": coverage(chosen, batch, width) for width in (4, 7)}}
        for key, values in table.items():
            output[key].extend(values.cpu().tolist())
    return {name: np.asarray(values, dtype=float) for name, values in output.items()}


def compare(actual, baseline, rows, corpus):
    results = {}
    roots = corpus.roots[rows]
    opponents = sorted({corpus.opponents[root] for root in roots})
    for name in ["all", *opponents]:
        group = roots if name == "all" else [root for root in roots if corpus.opponents[root] == name]
        pool_ids = np.unique(group)
        used = np.isin(roots, pool_ids)
        for key in actual:
            delta = baseline[key] - actual[key] if key == "nll" else actual[key] - baseline[key]
            estimates = [float(delta[roots == root].mean()) for root in pool_ids]
            results.setdefault(name, {})[key] = {
                "value": float(actual[key][used].mean()), "original": float(baseline[key][used].mean()),
                "gain": mean(estimates), "ci95": mean_ci(estimates),
                "positions": int(used.sum()), "pools": len(pool_ids)}
    return results


def load_architecture(path):
    config = read(path / "config.json")["network"]
    net = JointReplyNetwork(**config)
    net.load_state_dict(torch.load(path / "state_dict.pt", weights_only=True, map_location="cpu"))
    return net, config


def widen(net, arch, copies, seed, asymmetry):
    """Preserve pretraining outputs while letting the duplicated channels specialize."""
    if copies != 2:
        raise ValueError("The widened initialization is defined for two copies")
    state = dict(net.state_dict())
    width = arch["width"]
    for name in ("context.0.weight", "context.0.bias", "context.1.weight", "context.1.bias",
                 "context.3.bias", "context.5.bias"):
        state[name] = state[name].repeat((copies, 1) if state[name].ndim == 2 else copies)
    for name in ("context.3.weight", "context.5.weight"):
        state[name] = state[name].repeat(copies, copies) / copies
    outgoing = state["context.7.weight"] / copies
    generator = torch.Generator().manual_seed(seed)
    difference = torch.randn(outgoing.shape, generator=generator) * (outgoing.std() * asymmetry)
    state["context.7.weight"] = torch.cat((outgoing + difference, outgoing - difference), dim=1)
    arch = arch | {"width": width * copies}
    wide = JointReplyNetwork(**arch)
    wide.load_state_dict(state)
    return wide, arch


def load_start(source, expansion, seed):
    net, arch = load_architecture(Path(source))
    return widen(net, arch, expansion["copies"], seed, expansion["asymmetry"]) if expansion else (net, arch)


def fit(args, design):
    train = PublicMenus(args.design.parent, [x for x in design["cohorts"] if x["fold"] == "train"], "cuda")
    fit_rows, valid = (np.flatnonzero(train.folds == n) for n in (0, 1))
    if not len(fit_rows) or not len(valid):
        raise ValueError("Train and validation cohorts must be nonempty")
    baseline = metrics(None, train, valid, design)
    setup = design["training"]
    input_lock = {str(args.design): digest(args.design)} | train.inputs
    print("Public positions", len(fit_rows), "training,", len(valid), "validation", flush=True)
    frozen, results = {}, {}
    expanded = design.get("expanded")
    runs = {name: (path, None) for name, path in design["model_paths"].items()}
    if expanded:
        runs[expanded["name"]] = runs[expanded["parent"]][0], expanded
    for name, (start_path, expansion) in runs.items():
        source = Path(start_path)
        frozen.update({str(source / n): digest(source / n) for n in ("config.json", "state_dict.pt")})
        net, arch = load_start(start_path, expansion, setup["seed"])
        net.cuda()
        folder = args.output / name
        folder.mkdir(parents=True)
        selected = folder / "selected.pt"
        optim = torch.optim.AdamW(net.parameters(), lr=setup["lr"], weight_decay=.01)
        rng = np.random.default_rng(setup["seed"])
        curve, best, best_step = [], -float("inf"), None
        torch.cuda.reset_peak_memory_stats()
        begin = perf_counter()
        for step in range(1, setup["steps"] + 1):
            indices = rng.choice(fit_rows, size=setup["batch"])
            batch = train.batch(indices)
            net.train()
            probability = mixed_distribution(net, batch, design["learned_share"], amp=True)
            loss = -choice_likelihood(probability, batch, design["smoothing"]).log().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optim.step()
            if step % setup["check_every"] == 0:
                net.eval()
                values = compare(metrics(net, train, valid, design), baseline, valid, train)
                point = {"step": step, "loss": float(loss.detach().item()), "wall_seconds": perf_counter() - begin,
                         "validation": values}
                curve.append(point)
                gain = values["all"]["nll"]["gain"]
                if gain > best:
                    best, best_step = gain, step
                    temporary = selected.with_suffix(".tmp")
                    torch.save(net.state_dict(), temporary)
                    temporary.replace(selected)
                print(name, step, round(gain, 5), flush=True)
        results[name] = {"curve": curve, "parameters": sum(p.numel() for p in net.parameters()),
                         "training_positions": len(fit_rows), "draws": setup["steps"] * setup["batch"],
                         "cuda_peak_bytes": torch.cuda.max_memory_allocated(), "selected_step": best_step,
                         "selected_sha256": digest(selected), "architecture": arch, "source": start_path,
                         "expansion": expansion}
    if any(digest(Path(path)) != sha for path, sha in (input_lock | frozen).items()):
        raise RuntimeError("A preregistered training input changed during fitting")
    save(args.output / "training.json", {"design_sha256": digest(args.design), "fit_inputs": input_lock,
         "starting_models": frozen, "models": results, "coverage": train.coverage, "api_calls": 0})


@torch.inference_mode()
def cpu_profile(net, corpus, design):
    subset = np.linspace(0, len(corpus.roots) - 1, num=min(128, len(corpus.roots)), dtype=int)
    timings = []
    for row in subset:
        batch = corpus.batch(np.asarray([row]))
        sample = {key: value.cpu() for key, value in batch.items()}
        start = perf_counter()
        values = mixed_distribution(net, sample, design["learned_share"])
        values.topk(min(7, values.shape[1]), dim=1)
        timings.append((perf_counter() - start) * 1000)
    return {"positions": len(subset), "p50_ms": float(np.quantile(timings, .5)), "p95_ms": float(np.quantile(timings, .95))}


def audit(args, design):
    training = args.output / "training.json"
    fitted = read(training)
    if fitted["design_sha256"] != digest(args.design):
        raise ValueError("Use the same preregistration in fitting and audit")
    fit_inputs = fitted["fit_inputs"] | fitted["starting_models"]
    if any(digest(Path(path)) != sha for path, sha in fit_inputs.items()):
        raise RuntimeError("A fitted artifact's training input changed")
    held = PublicMenus(args.design.parent, [x for x in design["cohorts"] if x["fold"] == "held"], "cuda")
    for path in fit_inputs:
        file = Path(path)
        if file.name == "registration.json":
            registration = read(file)
            if (not set(registration["pools"].values()).isdisjoint(held.pools.values())
                    or registration["opponent"] in held.opponents.values()):
                raise RuntimeError("Training and evaluation overlap in pools or trajectories")
    rows = np.flatnonzero(held.folds == 2)
    baseline = metrics(None, held, rows, design)
    results, predicted = {}, {}
    for name, state in fitted["models"].items():
        path = args.output / name / "selected.pt"
        if digest(path) != state["selected_sha256"]:
            raise RuntimeError("The selected model changed before the held audit")
        net, arch = load_start(state["source"], state["expansion"], design["training"]["seed"])
        if arch != state["architecture"]:
            raise ValueError("The held inference architecture differs from training")
        starting = metrics(net.cuda().eval(), held, rows, design)
        before = compare(starting, baseline, rows, held)
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        predicted[name] = metrics(net, held, rows, design)
        after = compare(predicted[name], baseline, rows, held)
        profile = cpu_profile(net.cpu(), held, design)
        results[name] = {"before": before, "after": after, "cpu": profile,
                         "vs_warm_start": compare(predicted[name], starting, rows, held)}
        print(name, after["all"], profile, flush=True)
    gate = design["gate"]
    candidate = results[design["candidate"]]
    groups = candidate["after"]
    primary = groups["all"]
    passes = {"gain": primary["nll"]["gain"] >= gate["min_nll_gain"],
              "positive_ci": primary["nll"]["ci95"][0] > 0.,
              "top7": 100 * primary["top7"]["gain"] >= -gate["maximum_top7_regression_pp"],
              "families": min(group["nll"]["gain"] for rival, group in groups.items() if rival != "all")
                          >= gate["minimum_group_gain"],
              "latency": candidate["cpu"]["p95_ms"] <= gate["maximum_cpu_p95_ms"]}
    contrasts = {f"{name}_vs_large": compare(scores, predicted["large"], rows, held)
                 for name, scores in predicted.items() if name != "large"}
    save(args.output / "audit.json", {"training_sha256": digest(training), "held_inputs": held.inputs,
         "coverage": held.coverage, "results": results, "gate": passes, "qualified": all(passes.values()),
         "capacity_contrasts": contrasts, "acceptance": False, "api_calls": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("fit", "audit"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        parser.error("This capacity comparison uses the Windows CUDA device")
    if args.phase == "fit" and args.output.exists():
        parser.error("Use a fresh fit output")
    (fit if args.phase == "fit" else audit)(args, read(args.design))
