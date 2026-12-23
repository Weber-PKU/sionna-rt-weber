"""A run on a whole site: a user in a car, reached through its windows, among bodies that shade. It needs the campus site with
its demo job (RT_SITE_ROOT) and is skipped elsewhere."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from sionna.rt.sim.data.jobspec import Job
from sionna.rt.sim.data.run import Run
from sionna.rt.sim.engine.run import FINISHED, run_job

SITE = Path(os.environ.get("RT_SITE_ROOT", "."))
DEMO = SITE / "jobs/track/demo.json"
pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not DEMO.exists(), reason="no site with jobs/track/demo.json (set RT_SITE_ROOT)")]


def first_moments(folder: Path, **more) -> Run:
    """The first 50 ms of the demo from one station, with fewer rays than a study would take."""
    fields = json.loads(DEMO.read_text(encoding="utf-8"))
    fields.update(name=folder.name, window={"start_ms": 0, "stop_ms": 50}, stations=["J"], lookahead_ms=20, block_ms=50,
                  preview_ms=20, **more)
    for name in ("pass1", "pass3"):
        if fields.get(name):
            fields[name] = {**fields[name], "samples_per_src": 64_000_000}
    assert run_job(Job(fields, SITE), folder) == FINISHED
    return Run.open(folder)


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> dict[str, Run]:
    folder = tmp_path_factory.mktemp("site")
    return {mode: first_moments(folder / mode, blockage=mode) for mode in ("cut", "knife_edge")}


def power_db(run: Run, link: int) -> np.ndarray:
    """The power of a link at every solved instant, all passes."""
    power = [(np.abs(run.paths(link, t).a) ** 2).sum() for t in range(0, 51, 5)]
    return 10 * np.log10(np.maximum(power, 1e-30))


def in_a_car(run: Run) -> list[int]:
    """The links of the users that a car carries."""
    world = json.loads((run.folder / "world.json").read_text(encoding="utf-8"))
    kind = {a["id"]: a.get("class") for a in world["agents"]}
    carried = {u["id"] for u in world["ues"] if kind[u["carrier"]] == "car"}
    return [link["id"] for link in run.links if link["ue"] in carried]


def test_a_user_in_a_car_is_reached_through_its_windows(runs):
    for mode, run in runs.items():
        links = in_a_car(run)
        assert links, "the demo has a user in a car"
        for link in links:
            paths = run.paths(link, 20)
            assert len(paths) and np.isfinite(paths.a).all(), mode
            assert (paths.types == 4).any(), "some paths pass through glass"


def test_the_users_own_car_does_not_shade_it(runs):
    """Bodies that shade weaken what passes near them. The car that a user sits in is no such body: its windows let paths
    through and its shell stops them in either mode, so the link must not lose or gain more than others do."""
    for link in in_a_car(runs["cut"]):
        change = power_db(runs["knife_edge"], link) - power_db(runs["cut"], link)
        assert np.abs(np.median(change)) < 6.0
