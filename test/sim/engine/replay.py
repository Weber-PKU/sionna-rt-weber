"""Gives several runs of a job the same launches. A launch is not repeatable to the last bit: rays end in any order, and which of two
nearly equal edges names a path depends on it. With the launches of the first run given to all, everything else has to be equal bit
for bit, whoever computes it.

    use(folder, monkeypatch)     in this process, and in those of the cards that it starts
"""
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

from sionna.rt.sim.engine import crew, moving

FOLDER = "SIM_TEST_LAUNCHES"
LAUNCHES = [name for name in ("_rays", "_diffuse_rays", "_rays_from") if hasattr(moving.MovingRun, name)]


def _kept(name: str):
    usual = getattr(moving.MovingRun, name)

    def do(self, *asked):
        job = hashlib.sha256(json.dumps(self.job.fields, sort_keys=True).encode()).hexdigest()[:12]
        file = Path(os.environ[FOLDER]) / f"{job}{name}_{'_'.join(map(str, asked))}.pkl"
        if not file.exists():
            part = file.with_suffix(f".{os.getpid()}")
            part.write_bytes(pickle.dumps(usual(self, *asked)))
            os.replace(part, file)
        return pickle.loads(file.read_bytes())
    return do


def use(folder: Path, patch) -> None:
    folder.mkdir(exist_ok=True)
    patch.setenv(FOLDER, str(folder))
    for name in LAUNCHES:
        patch.setattr(moving.MovingRun, name, _kept(name))
    patch.setattr(crew, "command", lambda *words: [sys.executable, "-s", __file__, *words])


if __name__ == "__main__":
    from sionna.rt.sim.processes import end_with_parent
    end_with_parent()
    for name in LAUNCHES:
        setattr(moving.MovingRun, name, _kept(name))
    crew.serve_card()
