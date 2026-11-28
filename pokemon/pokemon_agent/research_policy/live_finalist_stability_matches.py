"""Run and audit the registered independent-confirmation experiment."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

from . import live_finalist_prior, live_finalist_prior_audit, live_finalist_prior_matches
from .live_finalist_stability import CONFIRMATION_RESERVE_SECONDS, StableTerminal
from .terminal_gate_audit import digest


base_method = live_finalist_prior_matches.method
base_lock = live_finalist_prior_matches.lock
base_evaluate = live_finalist_prior_matches.evaluate


def method():
    return base_method() | {
        "algorithm": "nominate one alternative on the first draw and require positive independent confirmation",
        "selection_options": "all eligible finalists",
        "confirmation_options": "frozen action and nominated alternative only",
        "confirmation_reserve_seconds": CONFIRMATION_RESERVE_SECONDS,
        "second_sample_must_be_positive": True,
    }


def lock(args, cards, spec):
    result = base_lock(args, cards, spec)
    inputs = result["public_terminal"]["inputs"]
    files = (Path(__file__), Path(__file__).with_name("live_finalist_stability.py"))
    inputs.update({str(path): digest(path) for path in files})
    return result


def evaluate(root, cards, rival, args, spec):
    with patch.object(live_finalist_prior, "PriorTerminal", StableTerminal):
        return base_evaluate(root, cards, rival, args, spec)


def audit(args):
    with patch.object(live_finalist_prior_audit, "method", method):
        live_finalist_prior_audit.run(args)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "audit":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--design", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        audit(parser.parse_args(sys.argv[2:]))
    else:
        with patch.multiple(live_finalist_prior_matches, method=method, lock=lock, evaluate=evaluate):
            live_finalist_prior_matches.main()


if __name__ == "__main__":
    main()
