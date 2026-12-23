"""The comparison of runs: equal runs, a missing path, a changed coefficient, renumbered objects."""
import json
from dataclasses import replace

import numpy as np
import pytest
from small_runs import moving_run, still_run

from sionna.rt.sim.data.compare import compare_paths, compare_runs, match_paths, nmse_db, same_as_repeat
from sionna.rt.sim.data.run import Run


def test_equal_runs_have_no_difference(tmp_path):
    for make, name in ((still_run, "s"), (moving_run, "m")):
        make(tmp_path / f"{name}1"); make(tmp_path / f"{name}2")
        r = compare_runs(tmp_path / f"{name}1", tmp_path / f"{name}2")
        s = r.summary()
        assert s["only_a"]["worst"] == s["only_b"]["worst"] == 0 and s["channel_nmse_db"]["worst"] <= -300 and same_as_repeat(r, r) == []
        assert "links" in r.text()


def test_order_and_numbers_do_not_matter(tmp_path):
    still_run(tmp_path / "a")
    p = Run.open(tmp_path / "a").paths(0)
    q = p.keep(np.random.default_rng(0).permutation(len(p)))
    i, j = match_paths(p, q)
    assert len(i) == len(p) and np.array_equal(p.tau[i], q.tau[j]) and compare_paths(p, q).nmse_db <= -300


def test_what_is_missing_or_changed_is_measured(tmp_path):
    still_run(tmp_path / "a")
    p = Run.open(tmp_path / "a").paths(0)
    weak = np.argmin(p.power())
    d = compare_paths(p, p.keep(np.arange(len(p)) != weak))
    assert d.matched == len(p) - 1 and np.isclose(d.only_a, p.power()[weak] / p.power().sum()) and d.only_b == 0
    louder = replace(p, a=p.a * 1.01, tau=p.tau + 2e-13)
    d = compare_paths(p, louder)
    assert d.matched == len(p) and np.isclose(d.nmse_db, -40, atol=0.01) and np.isclose(d.delay_s, 2e-13) and np.isclose(d.power_db, 20 * np.log10(1.01))
    assert compare_paths(p, replace(p, tau=p.tau + 1e-9)).matched == 0                     # 30 cm longer: other paths
    assert compare_paths(p, replace(p, objects=p.objects + 1)).matched < len(p)            # another wall


def test_runs_are_matched_by_the_names_of_their_objects(tmp_path):
    still_run(tmp_path / "a"); still_run(tmp_path / "b")
    f = tmp_path / "b" / "objects.json"
    new = {k: (k + 2) % 6 for k in range(6)}                                              # another process numbers objects anew
    f.write_text(json.dumps({str(new[int(k)]): v for k, v in json.loads(f.read_text()).items()}))
    for npz in (tmp_path / "b" / "raw").glob("*.npz"):
        z = dict(np.load(npz)); o = z["objects"].astype(int); none = 255 if "pack_version" in z else -1
        z["objects"] = np.where(o == none, none, (o + 2) % 6).astype(z["objects"].dtype)
        np.savez(npz, **z)
    assert compare_runs(tmp_path / "a", tmp_path / "b").summary()["only_a"]["worst"] == 0


def test_a_worse_run_is_told_from_a_repeat(tmp_path):
    for k, seed in (("a", 0), ("b", 0), ("c", 1)):
        still_run(tmp_path / k, seed)
    repeat, other = compare_runs(tmp_path / "a", tmp_path / "b"), compare_runs(tmp_path / "a", tmp_path / "c")
    assert same_as_repeat(repeat, repeat) == [] and any("channel" in x for x in same_as_repeat(other, repeat))


def test_solutions_of_one_chain_table(tmp_path):
    moving_run(tmp_path / "m")
    p = Run.open(tmp_path / "m").paths(2, 105)
    q = replace(p, tau=p.tau + 1e-9).keep(np.arange(len(p))[::-1])                       # by_chain does not look at delays
    assert compare_paths(p, q, by_chain=True).matched == len(p)


def test_an_unfinished_run_is_refused_unless_asked_for(tmp_path):
    for k in "ab":
        moving_run(tmp_path / k)
    f = tmp_path / "b" / "run.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "complete": False}))
    (tmp_path / "b" / "paths" / "A" / "0000110.npz").unlink()                             # it stopped before the second block
    with pytest.raises(ValueError, match="b .* is not complete"):
        compare_runs(tmp_path / "a", tmp_path / "b")
    r = compare_runs(tmp_path / "a", tmp_path / "b", unfinished=True, samples=4)
    assert {x["t_ms"] for x in r.rows} == {100, 103, 106, 109} and r.summary()["only_a"]["worst"] == 0
    for block in (tmp_path / "b" / "paths").rglob("*.npz"):
        block.unlink()
    with pytest.raises(ValueError, match="no stored time in common"):
        compare_runs(tmp_path / "a", tmp_path / "b", unfinished=True)


def test_links_without_paths_are_counted_apart(tmp_path):
    for k in "abc":
        still_run(tmp_path / k)
    for k, users in (("b", [0]), ("c", [0, 1])):                                          # these users of station A lose their paths
        npz = tmp_path / k / "raw" / "A_pass1.npz"
        z = dict(np.load(npz)); z["valid"][users] = False
        np.savez(npz, **z)
    r = compare_runs(tmp_path / "a", tmp_path / "b")
    assert (len(r.rows), r.only_one, r.neither) == (5, 1, 0) and r.summary()["channel_nmse_db"]["worst"] <= -300 and "1 links and times without a path" in r.text()
    both = compare_runs(tmp_path / "b", tmp_path / "c")
    assert (len(both.rows), both.only_one, both.neither) == (4, 1, 1)
    assert any("without a path" in x for x in same_as_repeat(both, compare_runs(tmp_path / "a", tmp_path / "a")))


def test_nmse():
    assert nmse_db([1.1], [1.0]) == np.float64(10 * np.log10(np.abs(1.1 - 1.0) ** 2)) and nmse_db([0], [0]) == -300 and nmse_db([1], [0]) == np.inf
