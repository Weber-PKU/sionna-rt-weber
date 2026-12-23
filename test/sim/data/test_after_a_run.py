"""What follows a run: its check, its curves over time, the project made of it, and which chains were solved when."""
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from small_runs import moving_run, random_paths, still_run

from sionna.rt.sim.data import check, project
from sionna.rt.sim.data.check import _monitor, check_run, write_curves
from sionna.rt.sim.data.curves import CURVES, Curves
from sionna.rt.sim.data.exportlock import Busy, writing
from sionna.rt.sim.data.files import read_json, sha256
from sionna.rt.sim.data.project import pack_project, project_problems
from sionna.rt.sim.data.run import Run
from sionna.rt.sim.data.site import code_version
from sionna.rt.sim.data.solved import SolvedSet


def finished_moving(folder):
    """A small moving run with the records that the check asks for."""
    moving_run(folder)
    (folder / "monitor.jsonl").write_text('{"tick": 110, "station": "A", "pass": 1, "check": "store_gap", "alarm": [], "share_max": 0.001, "share_median": 0}\n')
    info = read_json(folder / "run.json")
    info["blocks"] = {f"{f.parent.name}/{f.stem}": {"bytes": f.stat().st_size, "sha256": sha256(f)} for f in (folder / "paths").rglob("*.npz")}
    (folder / "run.json").write_text(json.dumps(info))
    return folder


def finished_still(folder):
    """A small still run whose delays fit its points, with its channel and figures."""
    raws = still_run(folder)
    for (s, number), raw in raws.items():
        station, count = np.array([0 if s == "A" else 40, 0, 10.0]), (raw.types != 0).sum(-1)
        for n, user in enumerate(raw.meta["rx_positions"]):
            for p in range(raw.num_paths):
                corners = np.vstack([station, raw.vertices[n, p, :count[n, p]], user]).astype(float)
                raw.tau[n, p] = np.linalg.norm(np.diff(corners, axis=0), axis=1).sum() / 299792458.0
        for k in range(3):                                        # interactions come first, then nothing
            raw.types[:] = -np.sort(-raw.types.astype(int), -1)
        raw.objects[:] = np.where(raw.types == 0, -1, np.maximum(raw.objects, 0))
    for (s, number), raw in raws.items():
        raw.save(folder / f"raw/{s}_pass{number}", pack="compact" if number == 2 else None)
    (folder / "scene").mkdir(); (folder / "scene/scene.xml").write_text("<scene/>"); (folder / "meta.json").write_text("{}")
    run = Run.open(folder)
    np.save(folder / "H.npy", np.stack([run.channel(k).reshape(5, -1) for k in sorted(l["id"] for l in run.links)]))
    (folder / "metrics.json").write_text(json.dumps([{"id": l["id"], "n_paths": sum(len(run.read(l["id"], 0, n)) for n in (1, 2))} for l in run.links]))
    return folder


# ------------------------------------------------------------------------------------------------ the check
@pytest.mark.slow
def test_a_sound_still_run_passes(tmp_path):
    folder = finished_still(tmp_path / "s")
    r = check_run(folder)
    assert r["verdict"] == "pass", r["checks"]
    assert set(r["checks"]) == {"files, geometry, objects", "channel", "figures"} and "Verdict: **pass**" in (folder / "check/SUMMARY.md").read_text(encoding="utf-8")


def test_a_still_run_with_wrong_delays_or_channel_fails(tmp_path):
    folder = finished_still(tmp_path / "s")
    np.save(folder / "H.npy", 1.1 * np.load(folder / "H.npy"))
    z = dict(np.load(folder / "raw/A_pass1.npz")); z["tau"][z["valid"]] *= 1.001
    np.savez(folder / "raw/A_pass1.npz", **z)
    r = check_run(folder)
    assert {k: c["verdict"] for k, c in r["checks"].items()} == {"files, geometry, objects": "FAIL", "channel": "FAIL", "figures": "pass"}
    assert "A pass 1: path length differs" in r["checks"]["files, geometry, objects"]["value"]["problems"][0]


@pytest.mark.parametrize("damage, says", [
    (lambda f: (f / "raw/B_pass2.npz").unlink(), "missing raw/B_pass2.npz"), (lambda f: (f / "raw/A_pass1.json").unlink(), "missing raw/A_pass1.json"),
    (lambda f: (f / "H.npy").unlink(), "missing H.npy"), (lambda f: (f / "metrics.json").unlink(), "missing metrics.json"),
    (lambda f: [p.unlink() for p in [*(f / "raw").iterdir(), f / "H.npy"]], "missing raw/A_pass1.npz"),
    (lambda f: shutil.copy(f / "raw/A_pass1.npz", f / "raw/A_pass3.npz"), "pass 3 of station A is unexpected"),
    (lambda f: (f / "run.json").write_text((f / "run.json").read_text().replace('"complete": true', '"complete": false')), "the run is not finished")])
def test_a_still_run_with_missing_data_is_not_certified(tmp_path, damage, says):
    folder = finished_still(tmp_path / "s")
    damage(folder)
    r = check_run(folder)
    assert r["verdict"] == "FAIL" and says in r["checks"]["files, geometry, objects"]["value"]["problems"]


@pytest.mark.parametrize("damage, check_", [
    (lambda f: np.save(f / "H.npy", np.load(f / "H.npy")[:-1]), "channel"), (lambda f: np.save(f / "H.npy", np.load(f / "H.npy") * np.nan), "channel"),
    (lambda f: (f / "metrics.json").write_text((f / "metrics.json").read_text().replace('"id": 0,', '"id": 7,')), "figures"),
    (lambda f: (f / "metrics.json").write_text((f / "metrics.json").read_text().replace('"n_paths": ', '"n_paths": 1')), "figures")])
def test_results_that_do_not_belong_to_the_paths_are_found(tmp_path, damage, check_):
    folder = finished_still(tmp_path / "s")
    damage(folder)
    assert {k: c["verdict"] for k, c in check_run(folder)["checks"].items()}[check_] == "FAIL"


def test_reading_a_pass_that_is_missing_is_an_error(tmp_path):
    folder = finished_still(tmp_path / "s")
    (folder / "raw/B_pass2.npz").unlink()
    with pytest.raises(FileNotFoundError, match="is damaged: raw/B_pass2.npz is missing"):
        Run.open(folder).channel(1)


@pytest.mark.slow
def test_a_sound_moving_run_passes_and_gets_its_curves(tmp_path):
    folder = finished_moving(tmp_path / "m")
    r = check_run(folder, gpu=False)
    assert r["verdict"] == "pass" and [c["verdict"] for c in r["checks"].values()] == ["pass", "pass", "pass", "info", "pass"], r["checks"]
    curves, run = Run.open(folder).curves(), Run.open(folder)
    p = run.paths(3, 107)
    assert set(CURVES) <= set(curves) and curves["power_v"][3, 7] == pytest.approx((np.abs(p.a[:, :, 0]) ** 2).sum(), rel=1e-5)
    H = run.channel(3, 110)
    assert curves["gain_db"].shape == (4, 2) and curves["gain_db"][3, 1] == pytest.approx(10 * np.log10((np.linalg.svd(H, compute_uv=False)[:, 0] ** 2).mean()), abs=1e-3)


def test_a_run_with_one_station_is_read_without_other_processes(tmp_path, monkeypatch):
    """So its check also works in a script without a main guard on Windows, and in a notebook."""
    def no_processes(*_):
        raise AssertionError("it started processes")
    monkeypatch.setattr(check, "ProcessPoolExecutor", no_processes)
    run = Run.open(finished_moving(tmp_path / "m"))
    one = next(iter(run.stations))
    run.stations = {one: run.stations[one]}
    curves, errors = check.decode_all(run)
    assert errors == [] and (curves["power_v"][[l["station"] == one for l in run.links]] > 0).all()


@pytest.mark.slow
def test_what_is_wrong_with_a_moving_run_is_found(tmp_path):
    folder = finished_moving(tmp_path / "m")
    (folder / "preview/A/0000110.npz").unlink()
    block = folder / "paths/B/0000100.npz"
    z = dict(np.load(block)); z["p1_l1_kn_tick"] = z["p1_l1_kn_tick"].astype(int); z["p1_l1_kn_tick"][0] += 50
    np.savez(block, **z)
    with (folder / "monitor.jsonl").open("a") as f:
        f.write(2 * '{"tick": 100, "station": "A", "pass": 1}\n')
    checks = check_run(folder, gpu=False)["checks"]
    assert [checks[k]["verdict"] for k in ("complete", "integrity", "decode", "monitor")] == ["FAIL"] * 4
    assert checks["complete"]["value"]["missing_files"] == ["preview/A/0000110.npz"] and "steps outside the block" in checks["decode"]["value"]["errors"][0]
    with pytest.raises(ValueError, match="not every block decodes"):
        write_curves(folder)


@pytest.mark.parametrize("alarms, verdict", [(1, "pass"), (2, "FAIL")])
def test_paths_found_too_late_are_counted(tmp_path, alarms, verdict):
    line = lambda k: json.dumps({"tick": k, "station": "A", "pass": 1, "check": "store_gap", "alarm": [0] if k < alarms else [], "share_max": 0.02, "share_median": 0})
    (tmp_path / "monitor.jsonl").write_text("\n".join(map(line, range(25))))
    result = _monitor(SimpleNamespace(folder=tmp_path, links=[{}], stations=["A"]))
    assert result["value"]["store_gap_alarm_share_of_link_checks"] == alarms / 25 and result["verdict"] == verdict


def test_a_still_run_has_no_curves(tmp_path):
    still_run(tmp_path / "s")
    with pytest.raises(ValueError, match="no curves over time"):
        write_curves(tmp_path / "s")
    moving_run(tmp_path / "m")
    with pytest.raises(FileNotFoundError, match="check the run first"):
        Run.open(tmp_path / "m").curves()


def test_length_of_paths():
    from sionna.rt.sim.data.run import Paths
    assert check._length_error(Paths.none(2, 2), [0, 0, 0], [1, 0, 0]) == 0
    one = Paths(np.ones((2, 2, 2)), np.array([5.0, 3.0]) / 299792458.0, np.zeros(2), np.zeros((2, 3)), np.zeros((2, 3)), np.array([[1, 0], [0, 0]]), np.zeros((2, 2), int),
                points=np.array([[[0, 4, 0], [9, 9, 9]], [[7, 7, 7], [8, 8, 8]]], float))
    # by the point (0, 4, 0), where the user stands: 5 m, as its delay says; straight: 5 m against 3
    assert check._length_error(one, [3, 0, 0], [0, 4, 0]) == pytest.approx(2 / 3) and check._length_error(one.keep([1]), [0, 0, 0], [0, 0, 3]) < 1e-12


# ------------------------------------------------------------------------------------------------ curves
def test_curves_follow_the_paths():
    """Two blocks with chains that come and go: every curve against the formula, step by step."""
    rng, types = np.random.default_rng(2), np.array([[0, 0], [1, 0], [8, 1], [4, 1]])
    curves, before, truth = Curves(1, 0, 20), None, []
    for block in (0, 10):
        rows = []
        for k in range(block, block + 10):
            on = np.array([c for c in range(4) if c == 0 or (k // (2 + c)) % 2])
            a, tau, fd, k_t, k_r = random_paths(rng, (len(on),))
            truth.append((on, a, tau, fd, k_t, k_r)); rows.append((on, np.full(len(on), k), a, tau, fd, k_t, k_r))
        c = [np.concatenate(x) for x in zip(*rows)]
        o = np.lexsort((c[1], c[0]))
        curves.add(0, {1: dict(zip(("kn_chain", "kn_tick", "kn_a", "kn_tau", "kn_fd", "kn_kt", "kn_kr"), (x[o] for x in c)))}, {1: np.array([0, 1, 2, 3])}, 1e-6, block, block + 9)
    v = {k: x[0] for k, x in curves.values.items()}
    for k, (on, a, tau, fd, k_t, k_r) in enumerate(truth):
        p = (np.abs(a[:, :, 0]) ** 2).sum(1); total = p.sum(); spread = lambda x: np.degrees(np.sqrt(-2 * np.log(min(abs((p * np.exp(1j * x)).sum()) / total, 1))))
        want = {"power_v": total, "count": len(on), "strongest": p.max(), "los": p[on == 0].sum(), "transmission": p[on == 3].sum(),
                "delay_ns": 1e9 * np.sqrt((p * (tau - (p * tau).sum() / total) ** 2).sum() / total), "asa_deg": spread(np.arctan2(k_r[:, 1], k_r[:, 0])),
                "zsd_deg": spread(np.arccos(k_t[:, 2])), "doppler_hz": np.abs(fd)[p >= 0.01 * p.max()].max()}
        for name, x in want.items():
            assert v[name][k] == pytest.approx(x, rel=1e-4, abs=1e-4 if name in ("asa_deg", "zsd_deg", "delay_ns") else 1e-14), (k, name)
        now = dict(zip(on.tolist(), p))
        if before is None:
            assert np.isnan(v["switched"][k])
        else:
            new, gone = sum(x for c, x in now.items() if c not in before) / total, sum(x for c, x in before.items() if c not in now) / sum(before.values())
            assert v["switched"][k] == pytest.approx(min(max(new, gone), 1), rel=1e-4, abs=1e-7), k
        before = now


# ------------------------------------------------------------------------------------------------ the solved set
def test_which_chains_are_solved_at_a_time():
    rng = np.random.default_rng(0)
    found = [np.unique(rng.choice(np.arange(0, 1001, 20), n)) for n in rng.integers(1, 6, 60)]
    table = {"ue": np.zeros(60), "found_indptr": np.r_[0, np.cumsum([len(f) for f in found])], "found_ticks": np.concatenate(found), "first_ms": np.array([f[0] for f in found]),
             "dyn": rng.random(60) < 0.4}
    time = {"start_ms": 0, "stop_ms": 1000, "discovery_ms": 20, "lookahead_ms": 100, "keep_ms": 200, "diffuse_discovery_ms": 40}
    solved = SolvedSet(table, time)
    for t in (0, 3, 17.5, 300, 960, 1000, 200, 210):                                       # forward, then back
        last = min(-(-(t + 100) // 20) * 20, 1000)
        want = np.array([((f >= t - 200) & (f <= last)).any() for f in found])
        assert np.array_equal(solved.at(t), want), t
        launch = int(t // 40) * 40
        still = want & (table["first_ms"] <= t + 200)
        assert np.array_equal(solved.diffuse_at(t), np.where(table["dyn"], want & np.array([launch in f for f in found]), still)), t


# ------------------------------------------------------------------------------------------------ projects
@pytest.fixture
def packed(tmp_path):
    check_run(finished_still(tmp_path / "s"))
    (tmp_path / "job.json").write_text(json.dumps({"name": "s", "site": "x", "note": "a test"}))
    pack_project(tmp_path / "p" / "s", tmp_path / "job.json", tmp_path / "s")
    return tmp_path / "p" / "s"


def test_a_project_is_complete_and_can_be_packed_again(packed):
    (packed / "exports/export.lock").touch()                  # stays there once anything was exported
    assert project_problems(packed) == [] and read_json(packed / ".rtviewer")["kind"] == "static"
    first = read_json(packed / "PROVENANCE.json")
    shutil.rmtree(packed / "rtlib")
    assert "missing rtlib" in project_problems(packed)
    again = pack_project(packed)
    assert project_problems(packed) == [] and again["packed"] == first["packed"] and again["run_files"] == first["run_files"]


def test_the_readme_of_a_project_works_without_this_package(packed):
    """The Python lines of README.md, in a process that finds neither sionna nor torch nor mitsuba."""
    text = (packed / "README.md").read_text(encoding="utf-8")
    code = "\n".join(line.strip() for line in text.split("```python")[1].split("```")[0].splitlines())
    block = "import sys\nfor m in ('sionna', 'mitsuba', 'drjit', 'torch'): sys.modules[m] = None\n"
    out = subprocess.run([sys.executable, "-s", "-c", block + code + "\nprint(H.shape)"], cwd=packed, capture_output=True, text=True)
    assert out.stdout.strip() == "(5, 2, 16)", out.stderr


def test_what_is_wrong_with_a_project_is_named(packed):
    (packed / "notes.txt").write_text("x")
    f = packed / "runs/x/s/H.npy"
    f.write_bytes(f.read_bytes()[:-1] + b"?")
    (packed / "exports/half").mkdir()
    bad = project_problems(packed)
    assert "unexpected notes.txt" in bad and "changed since packing: runs/x/s/H.npy" in bad and "exports/half has no export.json" in bad
    assert not any("changed" in b for b in project_problems(packed, quick=True))                    # the size is the same


def test_checking_a_project_runs_nothing_of_it(packed, tmp_path):
    """A project may come from anywhere: its reader is compared with the record, never imported."""
    (packed / "rtlib/__init__.py").write_text(f"open({str(tmp_path / 'ran')!r}, 'w')")
    assert "changed since packing: rtlib/__init__.py" in project_problems(packed) and not (tmp_path / "ran").exists()
    (packed / "code/sim/api.py").unlink(), (packed / "docs/more.md").write_text("x")
    bad = project_problems(packed, quick=True)
    assert "missing code/sim/api.py" in bad and "not in PROVENANCE: docs/more.md" in bad


def everything(folder):
    return {f.relative_to(folder).as_posix(): f.read_bytes() for f in sorted(folder.rglob("*")) if f.is_file() and "__pycache__" not in f.parts}


def test_a_project_refuses_another_run_of_the_same_name(packed, tmp_path):
    other = finished_still(tmp_path / "other" / "s")
    (other / "run.json").write_text(json.dumps({**read_json(other / "run.json"), "created": "another day"}))
    before = everything(packed)
    with pytest.raises(project.ProjectError, match="already holds another run .s, made None"):
        pack_project(packed, tmp_path / "job.json", other)
    assert everything(packed) == before


def test_a_job_that_did_not_make_the_run_is_refused(packed, tmp_path):
    before = everything(packed)
    (tmp_path / "wrong.json").write_text('{"name": "t", "site": "x"}')
    with pytest.raises(project.ProjectError, match="not the job that made this run: it differs in name"):
        pack_project(packed, tmp_path / "wrong.json")
    assert everything(packed) == before
    run = finished_still(tmp_path / "with" / "s")                                                       # a run that keeps its job is compared field by field
    (run / "job.json").write_text('{"name": "s", "site": "x", "pass1": {"max_depth": 6}}')
    (tmp_path / "deeper.json").write_text('{"name": "s", "site": "x", "pass1": {"max_depth": 7}}')
    with pytest.raises(project.ProjectError, match="differs in pass1.max_depth"):
        pack_project(tmp_path / "new", tmp_path / "deeper.json", run)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("fails", ["rtlib", "run", "rename"])
def test_a_packing_that_fails_leaves_the_project_as_it_was(packed, tmp_path, monkeypatch, fails):
    copy, rename, before = shutil.copytree, type(packed).rename, everything(packed)

    def copytree(source, place, *a, **how):
        copy(source, place, *a, **how)
        if type(packed)(place).name == fails:
            raise OSError("no space left on device")

    def renamed(self, place):
        if fails == "rename" and self.name == "docs" and self.parent.name == project.STAGE:              # rtlib is in place already
            raise PermissionError("somebody has it open")
        return rename(self, place)
    monkeypatch.setattr(shutil, "copytree", copytree), monkeypatch.setattr(type(packed), "rename", renamed)
    target = packed if fails != "run" else tmp_path / "new"
    with pytest.raises(OSError):
        pack_project(target, tmp_path / "job.json", tmp_path / "s")
    assert not target.exists() if fails == "run" else everything(packed) == before and project_problems(packed) == []
    monkeypatch.undo()
    pack_project(target, tmp_path / "job.json", tmp_path / "s")
    assert project_problems(target) == []


def test_a_packing_that_was_killed_between_two_steps_is_put_right(packed):
    (packed / project.STAGE).mkdir(), (packed / "rtlib").rename(packed / project.STAGE / "rtlib.old")
    project._clear(packed, packed / project.STAGE)
    assert project_problems(packed) == []


def test_a_copy_that_is_not_whole_is_named(packed, tmp_path):
    (packed / "runs/x/s/raw/A_pass1.npz").write_bytes(b"half")
    with pytest.raises(project.ProjectError, match="not whole .raw/A_pass1.npz"):
        pack_project(packed, tmp_path / "job.json", tmp_path / "s")
    (packed / "runs/x/s/raw/A_pass1.npz").unlink()
    with pytest.raises(project.ProjectError, match="is damaged: raw/A_pass1.npz is missing"):
        pack_project(packed)


def test_the_code_of_a_project_is_named_after_itself(packed):
    """Not after the engine that made the run, which was another commit."""
    record = read_json(packed / "PROVENANCE.json")
    assert (packed / "code/CODE_VERSION").read_text().strip() == (code_version() or "unknown") == record["code"]["version"] and record["code"]["made_the_run"] is False


def test_only_one_packs_a_project_at_a_time(packed):
    with writing(packed, "pack.lock", tidy=False), pytest.raises(Busy):
        pack_project(packed)
    assert project_problems(packed) == []


def test_a_run_that_is_not_done_is_no_project(tmp_path):
    folder = finished_moving(tmp_path / "m")
    info = read_json(folder / "run.json"); (folder / "run.json").write_text(json.dumps({**info, "complete": False}))
    (tmp_path / "job.json").write_text('{"name": "m", "site": "x"}')
    with pytest.raises(project.ProjectError, match="not complete"):
        pack_project(tmp_path / "p" / "m", tmp_path / "job.json", folder)
    with pytest.raises(project.ProjectError, match="no project at"):
        pack_project(tmp_path / "q")
    (finished_still(tmp_path / "s") / "job.json").unlink()
    with pytest.raises(project.ProjectError, match="is damaged: job.json is missing"):
        pack_project(tmp_path / "q", run=tmp_path / "s")
    assert not (tmp_path / "q").exists()


def test_a_run_that_keeps_its_job_is_packed_without_naming_it(tmp_path):
    check_run(finished_still(tmp_path / "s"))
    (tmp_path / "s" / "job.json").write_text('{"name": "s", "site": "x", "note": "kept"}')
    pack_project(tmp_path / "p", run=tmp_path / "s")
    assert project_problems(tmp_path / "p") == [] and read_json(tmp_path / "p" / "job.json")["note"] == "kept"
