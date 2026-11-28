"""Retain the crossed continuation and independent-draw matrix for each finalist."""

from pathlib import Path
from random import Random
import subprocess

import numpy as np

from ..sim import Showdown, fingerprint


BRIDGE = Path(__file__).with_name("battle_finalist_matrix_worker.cjs")
CONTROLLERS = ("simple/simple", "simple/interaction", "interaction/simple", "interaction/interaction")


class MatrixWorker(Showdown):
    def __enter__(self):
        self.process = subprocess.Popen(["node", str(BRIDGE)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True)
        return self


def outcomes(worker, frame, counts):
    turn, seat, options, scores, obs, indices, worlds = frame
    tables = []
    for setup, replies, weights in worlds:
        ranked = sorted(range(len(weights)), key=weights.__getitem__, reverse=True)
        selected = ranked[:3]
        rng = Random(fingerprint(["public-crossed-finalist-v1", seat, setup["events"], setup["lineups"]]))
        seeds = [[rng.randrange(65536) for _ in range(4)] for _ in range(4)]
        chosen = [replies[i] for i in selected]
        result = worker.call("matrix", setup=setup, options=options, replies=chosen, seeds=seeds)
        if "reason" in result:
            counts["label_reconstruction_" + result["reason"]] += 1
            continue
        values = np.asarray(result["values"], dtype=np.float32)
        counts["valid_terminal_continuations"] += int(np.isin(values, (0., .5, 1.)).sum())
        if (values.shape != (len(options), len(chosen), len(CONTROLLERS), len(seeds))
                or not np.isin(values, (0., .5, 1.)).all()):
            counts["label_incomplete_world"] += 1
            continue
        tables.append({"weights": [weights[i] for i in selected], "reply_indices": selected,
                       "replies": chosen, "public_lineups": setup["lineups"],
                       "seeds": seeds, "terminal": values.tolist()})
    if len(tables) != len(worlds):
        return None
    counts["labeled_frames"] += 1
    counts["labeled_options"] += len(options)
    return {"turn": turn, "seat": seat, "obs": obs.tolist(), "indices": indices, "moves": options,
            "mean_search": scores.mean(0).tolist(), "worst_search": scores.min(0).tolist(),
            "search": scores.tolist(), "worlds": tables}
