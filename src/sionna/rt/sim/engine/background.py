"""Writing files beside the main thread."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor


class Pen:
    """Writes files on a thread of its own, in the order they are handed over, so that the graphics card does not wait
    for the disk. At most `waiting` tasks wait; then hand_over() does, which bounds the memory they hold. An error of a
    task is raised by the next hand_over() or by finish(). Used as a context, the pen puts everything down and lets its
    thread end when the context is left."""

    def __init__(self, waiting: int = 8):
        self._pool, self._tasks, self._most = ThreadPoolExecutor(1), [], waiting
        self.waited_s = 0.0

    def hand_over(self, task, *args) -> None:
        while self._tasks and (self._tasks[0].done() or len(self._tasks) > self._most):
            self._wait_for(self._tasks.pop(0))
        self._tasks.append(self._pool.submit(task, *args))

    def finish(self) -> None:
        """Waits until everything is written."""
        while self._tasks:
            self._wait_for(self._tasks.pop(0))

    def __enter__(self) -> "Pen":
        return self

    def __exit__(self, kind, *_) -> None:
        try:
            self.finish()
        except Exception:                                    # noqa: BLE001
            if kind is None:                                 # else the error that ends the run is the one to tell
                raise
        finally:
            self._pool.shutdown()                            # after what is still waiting

    def _wait_for(self, task) -> None:
        start = time.time()
        task.result()
        self.waited_s += time.time() - start
