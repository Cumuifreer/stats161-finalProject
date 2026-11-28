"""Run the early terminal comparison across independent Showdown processes."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from random import Random
from time import perf_counter

import numpy as np

from ..sim import fingerprint
from .battle_finalist_matrix import MatrixWorker
from .battle_finalist_probe import scenarios
from .battle_opportunity import stable_targets
from .battle_precision_data import screen

LANES = 4
DRAWS = 8
TURN_LIMIT = 2
EXTRA_SECONDS = 1.45
TERMINAL_MARGIN = .04
IPC_SECONDS = .06


class ParallelPrecision:
    """Keep the batch atomic and cap wall time even if a worker hangs."""

    def __init__(self, cards, *, lanes=LANES):
        self.cards = cards
        self.lanes = lanes

    def __enter__(self):
        with ExitStack() as stack:
            self.workers = [stack.enter_context(MatrixWorker()) for _ in range(self.lanes)]
            self.executor = stack.enter_context(ThreadPoolExecutor(max_workers=self.lanes))
            for worker in self.workers:
                worker.call("configure", cards=self.cards)
            self.disabled = False
            self.exit = stack.pop_all()
        return self

    def __exit__(self, *exc):
        return self.exit.__exit__(*exc)

    @staticmethod
    def send(worker, setups, options, trials, deadline):
        ms = (deadline - perf_counter()) * 1000
        if ms <= 0:
            return {"reason": "budget", "pairs": 0}
        return worker.call("precision", setups=setups, options=options, trials=trials, budget_ms=ms)

    def run(self, setups, options, trials, deadline):
        if self.disabled:
            return {"reason": "disabled", "pairs": 0}
        jobs = {}
        for lane, worker in enumerate(self.workers):
            chunk = trials[lane::self.lanes]
            if chunk:
                handle = self.executor.submit(self.send, worker, setups, options, chunk, deadline - .04)
                jobs[handle] = lane
        done, pending = wait(jobs, timeout=max(0., deadline - perf_counter()))
        if pending:
            self.disabled = True
            for job in pending:
                try:
                    self.workers[jobs[job]].process.kill()
                except ProcessLookupError:
                    pass
            return {"reason": "wall_budget", "pairs": 0}
        outcomes, elapsed = [None] * len(trials), [None] * len(trials)
        reason, pairs = None, 0
        for job in sorted(done, key=jobs.__getitem__):
            lane = jobs[job]
            try:
                result = job.result()
            except (OSError, RuntimeError, ValueError):
                self.disabled = True
                return {"reason": "worker", "pairs": pairs}
            pairs += result["pairs"]
            if "reason" in result:
                reason = reason or result["reason"]
            else:
                outcomes[lane::self.lanes] = result["outcomes"]
                elapsed[lane::self.lanes] = result["elapsed"]
        if reason or perf_counter() >= deadline:
            return {"reason": reason or "wall_budget", "pairs": pairs}
        return {"outcomes": outcomes, "elapsed": elapsed, "pairs": pairs}


def independent_trials(setups, groups):
    visible = [(setup["seat"], setup["events"], setup["lineups"]) for setup in setups]
    trials = []
    for i, group in enumerate(groups):
        rng = Random(fingerprint(["live-early-two-half-v1", visible, i]))
        trials.extend(group | {"seed": [rng.randrange(65536) for _ in range(4)], "full": True,
                               "hp": .25 if draw % 2 == 0 else .75}
                      for draw in range(DRAWS))
    return trials


def stable_choice(outcomes, weights, alternatives):
    matrix = np.asarray(outcomes, dtype=float).reshape(len(weights), DRAWS, alternatives + 1, 2)[..., 0]
    if not np.isin(matrix, (0., .5, 1.)).all():
        raise ValueError("A completed trial needs valid terminal outcomes for every candidate")
    differences = matrix[..., 1:] - matrix[..., :1]
    _, supported = stable_targets(np.einsum("g,gda->da", weights, differences), TERMINAL_MARGIN)
    choice = int(supported.argmax())
    return choice + 1 if supported[choice] > 0 else 0


class ParallelTerminal:
    def __init__(self, pool, *, act):
        self.pool = pool
        self.act = act

    def __call__(self, actions, scores, labels, deadline, counts):
        choices = screen(scores)
        setups, groups, weights = scenarios(labels)
        if len(choices) < 2 or not groups:
            return 0
        if deadline - perf_counter() <= IPC_SECONDS + .2:
            counts["parallel_no_time"] += 1
            return 0
        trials = independent_trials(setups, groups)
        counts["parallel_attempts"] += 1
        counts["parallel_requested_pairs"] += len(trials)
        counts["parallel_requested_paths"] += len(trials) * len(choices)
        start = perf_counter()
        result = self.pool.run(setups, [actions[i] for i in choices], trials, deadline - IPC_SECONDS)
        counts["parallel_wall_us"] += round((perf_counter() - start) * 1e6)
        counts["parallel_finished_pairs"] += result["pairs"]
        if "reason" in result:
            counts[f"parallel_{result['reason']}"] += 1
            return 0
        counts["parallel_complete"] += 1
        counts["parallel_completed_paths"] += result["pairs"] * len(choices)
        selected = stable_choice(result["outcomes"], weights, len(choices) - 1)
        if selected:
            counts["parallel_supports"] += 1
            if self.act:
                return choices[selected]
        return 0
