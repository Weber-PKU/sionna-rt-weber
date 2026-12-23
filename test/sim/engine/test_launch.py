"""Launches are complete or fail in plain words: too small a buffer, too little memory. On a scene of Sionna."""
import numpy as np
import pytest

from sionna.rt.sim.data.tracing import GuardConfig, TraceConfig
from sionna.rt.sim.engine import memory
from sionna.rt.sim.engine.launch import GuardError, Launcher

USERS = np.array([[10.0, -3.0, 1.5], [0.0, 5.0, 1.5], [20.0, 2.0, 1.5], [-10.0, -4.0, 1.5], [5.0, 0.0, 1.5]])
TRACE = TraceConfig(max_depth=3, samples_per_src=500_000, max_num_paths_per_src=1000, seed=3)


@pytest.fixture(scope="module")
def scene():
    import sionna.rt as rt
    scene = rt.load_scene(rt.scene.simple_street_canyon_with_cars)
    scene.frequency = 3.5e9
    return scene


def trace(launcher, users=USERS):
    return launcher.trace([-30.0, 0.0, 10.0], np.zeros(3), users, tx_name="A")


@pytest.fixture(scope="module")
def whole(scene):
    return trace(Launcher(scene, TRACE))


def power(raw):
    return np.where(raw.valid, raw.path_power(), 0).sum(1)


def test_one_launch_suffices_and_the_next_one_knows_the_size(scene, whole):
    launcher = Launcher(scene, TRACE)
    first, second = trace(launcher).meta["batches"], trace(launcher).meta["batches"]
    assert len(first) == len(second) == 1 and first[0]["rx"] == [0, 5]
    assert first[0]["candidates"] == second[0]["candidates"] > TRACE.max_num_paths_per_src
    assert second[0]["candidates"] * Launcher.ROOM <= second[0]["buffer"] < first[0]["buffer"]


def test_a_user_without_paths_is_no_trouble(scene):
    raw = trace(Launcher(scene, TRACE), [[10.0, -3.0, -50.0], USERS[0]])                          # one below the ground
    assert raw.valid.sum(1)[0] == 0 < raw.valid.sum(1)[1]
    assert np.isfinite(raw.meta["duplicates_removed"]["max_power_share"])


def test_too_small_a_buffer_is_noticed_and_nothing_is_lost(scene, whole, monkeypatch):
    monkeypatch.setattr(Launcher, "FIRST_BUFFER", 1000)
    again = trace(Launcher(scene, TRACE))
    assert len(again.meta["batches"]) == 1
    few = whole.meta["batches"][0]["candidates"] // 3                                       # not enough for all users at once
    parts = trace(Launcher(scene, TRACE, GuardConfig(max_paths=few)))
    assert len(parts.meta["batches"]) > 1 and all(b["candidates"] <= b["buffer"] <= few for b in parts.meta["batches"])
    for raw in (again, parts):
        assert raw.valid.sum(1).tolist() == whole.valid.sum(1).tolist() and np.allclose(power(raw), power(whole), rtol=0.02)


def test_a_single_user_that_does_not_fit_is_an_error(scene):
    with pytest.raises(GuardError, match="guard.max_paths"):
        trace(Launcher(scene, TRACE, GuardConfig(max_paths=20)))


def out_of_memory_above(launcher, room, monkeypatch):
    """Makes the launcher's card hold only `room` candidates times users. Returns the launches tried."""
    solve, tried = launcher.solver, []

    def limited(scene, **settings):
        users = len(scene.receivers)
        tried.append((users, settings["max_num_paths_per_src"]))
        if users * settings["max_num_paths_per_src"] > room:
            try:
                raise RuntimeError("jit_malloc(): out of memory! Could not allocate 4294967296 bytes")
            except RuntimeError as cause:
                raise RuntimeError("dr.while_loop(): encountered an exception (see above).") from cause
        return solve(scene, **settings)
    monkeypatch.setattr(launcher, "solver", limited)
    return tried


def test_too_little_memory_splits_the_users_and_is_remembered(scene, whole, monkeypatch):
    launcher = Launcher(scene, TraceConfig(**{**TRACE.to_dict(), "max_num_paths_per_src": 1 << 15}))
    tried = out_of_memory_above(launcher, 3 << 15, monkeypatch)
    raw = trace(launcher)
    assert raw.valid.sum(1).tolist() == whole.valid.sum(1).tolist()
    assert tried == [(5, 1 << 22), (5, 1 << 15), (3, 1 << 15), (2, 1 << 15)]
    tried.clear()
    trace(launcher)
    assert [users for users, _ in tried] == [3, 2]


def test_a_full_card_is_told_in_plain_words(scene, monkeypatch):
    launcher = Launcher(scene, TRACE)
    out_of_memory_above(launcher, 0, monkeypatch)
    monkeypatch.setattr(memory, "held", lambda: {"total": 48e9, "free": 1.2e9, "mine": 2e9, "others": 44.8e9})
    with pytest.raises(memory.CardFull) as error:
        trace(launcher, USERS[:1])
    text = str(error.value)
    assert "from A to a single user" in text and "1.2 GB free" in text and "2.0 GB, other programs 44.8 GB" in text
    assert "choose another card" in text and "\n" not in text


def test_other_errors_are_not_taken_for_a_full_card(scene, monkeypatch):
    launcher = Launcher(scene, TRACE)
    monkeypatch.setattr(launcher, "solver", lambda *_, **__: (_ for _ in ()).throw(RuntimeError("something else")))
    with pytest.raises(RuntimeError, match="something else"):
        trace(launcher)
