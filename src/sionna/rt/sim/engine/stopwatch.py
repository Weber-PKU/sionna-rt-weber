"""Where the time of a run goes, by kind of work (run.json, "seconds")."""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager


class Stopwatch:
    def __init__(self, seconds: dict | None = None):
        """seconds: of the sessions before this one."""
        self.seconds = defaultdict(float, seconds or {})

    @contextmanager
    def __call__(self, kind: str):
        start = time.time()
        try:
            yield
        finally:
            self.seconds[kind] += time.time() - start
