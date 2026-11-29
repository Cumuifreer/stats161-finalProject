"""Run an isolated, paired test of a learned opponent-deployment prior."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from .. import blind85, lab85, quicksilver80
from ..combination_preview import distinct_options, signature
from ..combination_space import CardSpace
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..planning_bench import paired_gain
from ..sim import fingerprint
from ..strength import summarize
from . import opening_likelihood, study
from .providers import FLASH


def blend_prior(model, space, prior, telemetry):
    original = prior.scenarios

    @torch.inference_mode()
    def scenarios(reverse, predicted, ranked):
        original_actions, original_weights = original(reverse, predicted, ranked)
        teams, roles, tactical, labels = opening_likelihood.encode(reverse, space)
        distribution = model(torch.tensor([teams]), torch.tensor([roles], dtype=torch.float32),
                             torch.tensor([tactical], dtype=torch.float32))[0].softmax(dim=0)
        keys = distribution.topk(5).indices.tolist()
        actions = distinct_options(reverse)
        start = {signature(a): weight for a, weight in zip(original_actions, original_weights, strict=True)}
        mass = {key: .72 * weight for key, weight in start.items()}
        total = distribution[keys].sum().item()
        for index in keys:
            label = labels[index]
            mass[label] = mass.get(label, 0.) + .28 * distribution[index].item() / total
        base = {signature(a): a for a in original_actions}
        order = sorted(mass, key=mass.__getitem__, reverse=True)[:8]
        combined = sum(mass[label] for label in order)
        telemetry["proposed"] = len(set(order) - set(start))
        telemetry["baseline"] = original_actions
        telemetry["used"] = [base.get(label, actions[label]) for label in order]
        return telemetry["used"], [mass[label] / combined for label in order]

    return patch.object(prior, "scenarios", scenarios)


def evaluate(root, cards, rival, args, spec, new_prior):
    if not new_prior:
        return study.evaluate_arm(root, cards, rival, args, "frozen", spec)
    config = read(args.posterior / "config.json")
    if config["catalog"] != fingerprint(cards):
        raise ValueError("Wrong card catalog for opponent lineup model")
    model = opening_likelihood.DeploymentLikelihood(**config["network"])
    model.load_state_dict(torch.load(args.posterior / "state_dict.pt", weights_only=True))
    space = CardSpace(cards)
    original = lab85.play

    def play(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate):
        forecast = {}
        with blend_prior(model.eval(), space, candidate.preview.lead_prior, forecast):
            record = original(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate)
        foe = "p2" if seat == "p1" else "p1"
        actual = signature(record["lineups"][foe])
        record["learned_forecast"] = {
            "proposed": forecast.get("proposed", 0),
            "top5_control": actual in {signature(a) for a in forecast.get("baseline", [])[:5]},
            "top5_learned": actual in {signature(a) for a in forecast.get("used", [])[:5]},
        }
        return record

    with patch.object(lab85, "play", play):
        return study.evaluate_arm(root, cards, rival, args, "frozen", spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ace-trainer", type=Path, required=True)
    parser.add_argument("--quicksilver", type=Path, required=True)
    parser.add_argument("--posterior", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=Path("checkpoints/research-learn80/preview-outcome-v1"))
    parser.add_argument("--opponents", nargs="+", choices=(lab85.QUICKSILVER, *quicksilver80.GENERALIZATION), required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.pairs < 2 or args.workers < 1 or len(args.opponents) != len(set(args.opponents)):
        parser.error("Use fresh output, distinct opponents, and enough card pools for pairs")
    if lab85.QUICKSILVER_JEV in args.opponents:
        if args.pairs > 8:
            parser.error("This paid pilot allows at most 256 opponent requests")
        study.credential("TYPESAFE_API_KEY")
    args.deepseek = FLASH
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pairs))
    pools = pools_for(cards, roots)
    if any(not blind85.used_pools(cards, workspace).isdisjoint(pools.values())
           for workspace in (Path("."), *args.prior_workspace)):
        raise ValueError("The learned prior must be measured on fresh card pools")
    spec = read(Path("checkpoints/research80/draft-bundles-candidate.json"))
    lock = quicksilver80.freeze(args.ace_trainer, args.quicksilver, spec, args.pairs, False,
                                args.opponents, args.workers, cards)
    files = [Path(__file__), Path(study.__file__), Path(opening_likelihood.__file__)]
    for root in (args.teacher, args.posterior):
        files.extend(root / name for name in ("state_dict.pt", "config.json"))
    file_hashes = {str(path): sha256(path.read_bytes()).hexdigest() for path in files}
    save(args.output / "registration.json", {"pools": pools, "lock": lock, "sha256": file_hashes, "mix": .28})
    arms = ("frozen", "learned-prior")
    results = {arm: {root: {} for root in roots} for arm in arms}
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        jobs = {workers.submit(evaluate, root, cards, rival, args, spec, arm == "learned-prior"): (arm, root, rival)
                for root in roots for rival in args.opponents for arm in arms}
        for result in as_completed(jobs):
            arm, root, rival = jobs[result]
            games, cpu = result.result()
            results[arm][root][rival] = games
            save(args.output / "batches" / f"{root}-{rival}-{arm}.json", {"games": games, "python_cpu": cpu})
            print(arm, root, rival, sum(game["winner"] == game["actor"] for game in games), "/ 2", flush=True)
    if file_hashes != {str(path): sha256(path.read_bytes()).hexdigest() for path in files}:
        raise RuntimeError("Prior study inputs changed")
    report = {arm: {name: summarize([row[name] for row in rows.values()]) for name in args.opponents}
              for arm, rows in results.items()}
    for arm in arms:
        quicksilver80.print_report(report[arm])
    baseline = {str(root): record for root, record in results["frozen"].items()}
    gain = {name: paired_gain(results["learned-prior"], baseline, name) for name in args.opponents}
    save(args.output / "matches.json", {"pools": pools, "records": results, "report": report,
                                      "paired_gain": gain, "wall_seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
