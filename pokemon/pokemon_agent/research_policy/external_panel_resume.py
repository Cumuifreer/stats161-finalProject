"""Resume a registered panel with dedicated AlphaMon CUDA workers."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch

from . import external_panel as panel
from .external_matches import ALPHAMON


class SplitPools:
    """Keep Torch CUDA allocations confined to two processes for the entire run."""

    def __init__(self, *, max_workers, mp_context):
        if max_workers < 3:
            raise ValueError("Use at least three workers with dedicated CUDA workers")
        self.cpu = ProcessPoolExecutor(max_workers=max_workers - 2, mp_context=mp_context)
        self.cuda = ProcessPoolExecutor(max_workers=2, mp_context=mp_context)
        self.stack = ExitStack()

    def __enter__(self):
        self.stack.enter_context(self.cpu)
        self.stack.enter_context(self.cuda)
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def submit(self, function, path, root, opponent, cards, spec):
        workers = self.cuda if opponent == ALPHAMON else self.cpu
        return workers.submit(function, path, root, opponent, cards, spec)


if __name__ == "__main__":
    with patch.object(panel, "ProcessPoolExecutor", SplitPools):
        panel.main()
