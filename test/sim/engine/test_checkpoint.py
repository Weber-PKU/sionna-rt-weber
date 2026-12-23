"""What an unfinished run goes on from is whole at any moment, and files are whole or not there. No GPU."""

import numpy as np
import pytest

from sionna.rt.sim.engine import checkpoint as module
from sionna.rt.sim.engine.checkpoint import Checkpoint


def test_goes_on_from_the_last_state_with_its_parts(tmp_path):
    first = Checkpoint(tmp_path / "state")
    assert first.load() is None
    first.save({"done": 1}, {"pools": {"a": np.arange(3)}, "block_0": {"b": np.ones(2)}})
    first.save({"done": 2}, {"pools": {"a": np.arange(5)}}, obsolete=["block_0_00001.npz"])
    again = Checkpoint(tmp_path / "state")
    state, parts = again.load()
    assert state == {"done": 2} and [len(again.read(p)["a"]) for p in parts] == [3, 5]
    assert sorted(f.name for f in (tmp_path / "state").iterdir()) == sorted([*parts, "state.json"])
    again.save({"done": 3}, {"pools": {"a": np.arange(7)}})
    assert [len(again.read(p)["a"]) for p in Checkpoint(tmp_path / "state").load()[1]] == [3, 5, 7]


@pytest.mark.parametrize("at", ["a part", "the state"])
def test_a_kill_while_a_checkpoint_is_written_leaves_the_one_before(tmp_path, monkeypatch, at):
    first = Checkpoint(tmp_path / "state")
    first.save({"done": 1}, {"pools": {"a": np.arange(3)}})

    def killed(path, *_, **__):
        path.with_name(path.name + ".new").write_bytes(b"half")
        raise KeyboardInterrupt
    monkeypatch.setattr(module, "write_arrays" if at == "a part" else "write_json", killed)
    with pytest.raises(KeyboardInterrupt):
        first.save({"done": 2}, {"pools": {"a": np.arange(9)}})
    monkeypatch.undo()
    again = Checkpoint(tmp_path / "state")
    state, parts = again.load()
    assert state == {"done": 1} and [again.read(p)["a"].tolist() for p in parts] == [[0, 1, 2]]
    assert len(list((tmp_path / "state").iterdir())) == 2                      # what the kill left behind is gone
