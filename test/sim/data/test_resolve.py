"""Solving paths of a finished run again: what the resolver hands to the engine, without a scene or a GPU."""
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from small_runs import moving_run

from sionna.rt.sim.data.run import Run


@pytest.fixture
def resolver(tmp_path, monkeypatch):
    """A Resolver whose engine only notes what it is given and returns one path of field 1."""
    from sionna.rt.sim.data.resolve import Resolver
    from sionna.rt.sim.engine import solve, stage
    from sionna.rt.sim.propagation import transmission
    folder, asked = tmp_path / "m", []
    moving_run(folder)
    info = json.loads((folder / "run.json").read_text())
    trace = {"max_depth": 3, "refraction": True}
    (folder / "run.json").write_text(json.dumps({**info, "library_version": 3, "pass1": trace, "pass3": {**trace, "transmit_entries": ["glass_shelter"]}}))
    shutil.copy(folder / "chains" / "A_pass1.npz", folder / "chains" / "A_pass3.npz")
    of_run = lambda run: SimpleNamespace(modifiers=["crowns"], scene=None, bodies=None, stations=[], ids=SimpleNamespace(live=lambda x: x))
    monkeypatch.setattr(stage.Stage, "of_run", of_run)
    monkeypatch.setattr(transmission, "objects_of", lambda scene, bodies, entries, version: {4, 9} if entries == ["glass_shelter"] and version == 3 else set())

    def solve_chains(stage, trace, tables, chosen, t, points=False):
        asked.append(trace)
        return [{"chain": np.array([0]), "a": np.ones((1, 2, 2), np.complex64)}]
    monkeypatch.setattr(solve, "solve_chains", solve_chains)
    return Resolver(Run.open(folder)), asked


def test_modifiers_are_left_to_the_stage(resolver):
    again, _ = resolver
    assert again.stage.modifiers == ["crowns"] and not hasattr(again, "modifiers")                    # and applied once, by the engine
    assert (again.solve("A", 1, np.array([0]), 100)["a"] == 1).all()


def test_the_third_pass_is_told_what_may_transmit(resolver):
    again, asked = resolver
    again.solve("A", 3, np.array([0]), 100), again.solve("A", 1, np.array([0]), 100)
    assert asked[0].number == 3 and asked[0].transmitting == {4, 9} and asked[1].transmitting == frozenset()
