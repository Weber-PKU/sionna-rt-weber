"""Exports: the request is checked, the files hold the channels and paths of the run, and a stopped export goes on."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from small_runs import moving_run, still_run

from sionna.rt.sim.data import export, exportlock
from sionna.rt.sim.data import exportspec as xs
from sionna.rt.sim.data.export import Busy, export_run, plan_for, try_export
from sionna.rt.sim.data.metrics import layer_gain, strongest_layer
from sionna.rt.sim.data.run import Run

CPU = {"device": "numpy"}


@pytest.fixture
def moving(tmp_path):
    moving_run(tmp_path / "m")
    return Run.open(tmp_path / "m")


@pytest.fixture
def still(tmp_path):
    still_run(tmp_path / "s")
    return Run.open(tmp_path / "s")


# ------------------------------------------------------------------------------------------------ the request
def test_defaults(moving, still):
    p = plan_for(moving, {})
    assert p.shape == [20, 5, 2, 16] and p.diffuse == "none" and p.filters is None and len(p.links) == 4 and p.ticks[:2] == [100, 101]
    assert plan_for(still, {"diffuse": "full"}).shape == [1, 5, 2, 16] and not plan_for(still, {"diffuse": "full"}).solves_diffuse


def test_steps_follow_the_run(tmp_path):
    moving_run(tmp_path / "m", solve_ms=0.5)
    run = Run.open(tmp_path / "m")
    assert plan_for(run, {"t1_ms": 102, "step_ms": 0.5}).ticks == [100, 100.5, 101, 101.5, 102] and plan_for(run, {"t1_ms": 102}).ticks == [100, 101, 102]
    with pytest.raises(xs.ExportError, match="multiple of the 0.5 ms"):
        plan_for(run, {"step_ms": 0.75})


def test_a_dataset_holds_whole_episodes(moving):
    p = plan_for(moving, {"layout": "dataset", "episode_ms": 8})
    assert p.shape == [4, 8, 2, 5, 16] and len(p.ticks) == 16 and [e["station"] for e in p.episodes] == ["A", "A", "B", "B"]
    assert plan_for(moving, {"layout": "dataset", "episode_ms": 8, "user_ports": "both"}).shape == [4, 8, 2, 5, 2, 16]
    with pytest.raises(xs.ExportError, match="no whole episode"):
        plan_for(moving, {"layout": "dataset"})


@pytest.mark.parametrize("request_, says", [
    ({"settings": {"bs": {"polarisation": "V"}}}, "did you mean polarization"),
    ({"settings": {"bs": {"vertical_spacing": -1}}}, "vertical_spacing must lie"),
    ({"settings": {"bs": {"num_rows": 5000}}}, "at most 64"),
    ({"settings": {"freq": {"num_prb": 4000}}}, "at most 275"),
    ({"settings": {"freq": {"scs_khz": 7}}}, "scs_khz must be one of"),
    ({"settings": {"motion": {}}}, "unknown field settings.motion"),
    ({"filters": {"clases": ["los"]}}, "did you mean classes"),
    ({"filters": {"materials_off": ["gold"]}}, "no material 'gold'"),
    ({"filters": {"classes": ["diffuse"]}}, "keeps diffuse paths only, and diffuse is none"),
    ({"filters": {"classes": ["los"], "depths": [1, 2]}}, "no path of these classes has one of these depths"),
    ({"filters": {"classes": ["specular", "diffraction"], "depths": [0]}}, "no path of these classes has one of these depths"),
    ({"stepms": 2}, "unknown field stepms"),
    ({"links": [99]}, "no link 99"),
    ({"t0_ms": 0}, "must lie inside the run"),
    ({"channels": False}, "choose channels"),
    ({"diffuse": "preview", "settings": {"bs": {"polarization": "V"}}}, "cross-polarised station only.*full .solved again"),
    ({"diffuse": "preview", "settings": {"bs": {"orientation_deg": [0, 0, 0]}}}, "own orientation only"),
])
def test_a_mistaken_request_is_refused(moving, request_, says):
    with pytest.raises(xs.ExportError, match=says):
        plan_for(moving, request_)


def test_filters_choose_paths(moving):
    p = plan_for(moving, {"diffuse": "full", "filters": {"classes": ["specular", "diffuse"], "materials_off": ["brick_wall"]}})
    types = np.array([[0, 0], [1, 0], [1, 1], [1, 2], [8, 1], [4, 1]], np.uint8)
    objects = np.array([[-1, -1], [0, -1], [0, 1], [2, 2], [0, 0], [4, 0]])                        # odd objects are brick
    assert p.keep(types, objects, xs.material_names(moving.objects)).tolist() == [False, True, False, True, False, True]
    assert plan_for(moving, {"diffuse": "full", "filters": {"classes": ["los"]}}).diffuse == "none"      # nothing of it would be kept


# ------------------------------------------------------------------------------------------------ the files
def test_channels_and_tables_equal_the_run(moving, tmp_path):
    record = export_run(moving.folder, {**CPU, "links": [1, 2], "t0_ms": 104, "t1_ms": 112, "step_ms": 4, "paths": True, "diffuse": "preview"}, tmp_path / "x")
    assert record["status"] == "done" and record == json.loads((tmp_path / "x/export.json").read_text()) and not (tmp_path / "x/state.json").exists()
    for link in (1, 2):
        H = np.load(tmp_path / "x" / record["files"]["H"][str(link)])
        assert H.shape == tuple(record["shape"]) and np.allclose(H, moving.channel(link, [104, 108, 112]), rtol=1e-5, atol=1e-14)
        table, = (np.load(tmp_path / "x" / f) for f in record["files"]["paths"][str(link)])
        p = moving.paths(link, 108)
        rows = table["p1_tick"] == 108
        assert np.array_equal(table["p1_chain"][rows], p.chain) and np.array_equal(table["p1_a"][rows], p.a) and "p2_tau" in table.files


def test_a_still_run_is_exported_too(still, tmp_path):
    record = export_run(still.folder, {**CPU, "links": [11], "diffuse": "full", "freq": "prb"}, tmp_path / "x")
    assert np.allclose(np.load(tmp_path / "x/H_link11.npy")[0], still.channel(11, freq="prb"), rtol=1e-5) and record["shape"] == [1, 20, 2, 16]


def test_the_gain_of_every_station_is_that_of_its_exported_link(moving, still, tmp_path):
    """Also when only the serving links are exported, and with other antennas than the run's."""
    more = {**CPU, "settings": {"bs": {"num_rows": 1, "polarization": "V"}, "ue": {"polarization": "V"}}}
    for name, run in (("moving", moving), ("still", still)):
        whole = export_run(run.folder, more, tmp_path / name)
        assert "station_gain" not in whole and not (tmp_path / name / "station_gain.npy").exists()
        serving = [l["id"] for l in run.links if l["station"] == ("A" if l["ue"] else "B")]
        r = export_run(run.folder, {**more, "links": serving, "station_gain": True}, tmp_path / f"{name}_serving")
        assert sorted(r["files"]["H"]) == sorted(map(str, serving)) and r["files"]["station_gain"] == "station_gain.npy" and not export.export_problems(tmp_path / f"{name}_serving")
        gain, of = np.load(tmp_path / f"{name}_serving/station_gain.npy"), r["station_gain"]
        assert list(gain.shape) == of["shape"] and gain.dtype == np.float32
        for l in run.links:
            H = np.load(tmp_path / name / f"H_link{l['id']}.npy")
            assert gain[:, of["users"].index(l["ue"]), of["stations"].index(l["station"])] == pytest.approx((np.abs(H) ** 2).mean((1, 2, 3)), rel=1e-5)


def test_the_gain_in_a_dataset(moving, tmp_path):
    torch = pytest.importorskip("torch")
    request = {**CPU, "layout": "dataset", "episode_ms": 5}
    r = export_run(moving.folder, request, tmp_path / "d")
    one = export_run(moving.folder, {**request, "links": [l["id"] for l in moving.links if l["station"] == "B"]}, tmp_path / "one")
    both, alone = (torch.load(tmp_path / f / "test.pt")["station_gain"].numpy() for f in ("d", "one"))
    export_run(moving.folder, CPU, tmp_path / "links")
    assert list(both.shape) == r["station_gain"]["shape"] == [8, 2, 2] and alone == pytest.approx(both[4:]) and one["station_gain"]["stations"] == ["A", "B"]
    for e, episode in enumerate(r["episodes"] if "episodes" in r else json.loads((tmp_path / "d/test_meta.json").read_text())[0]["episodes"]):
        first = episode["start_ms"] - 100
        for l in moving.links:
            H = np.load(tmp_path / f"links/H_link{l['id']}.npy", mmap_mode="r")[first:first + 5]
            assert both[e, l["ue"], "AB".index(l["station"])] == pytest.approx((np.abs(H) ** 2).mean(), rel=1e-5)
    assert not list((tmp_path / "d").glob("*.tmp.npy"))
    assert "station_gain" not in torch.load(export_run(moving.folder, {**request, "station_gain": False}, tmp_path / "off") and tmp_path / "off/test.pt")


def test_a_station_without_a_link_is_unknown(still, tmp_path):
    links = json.loads((still.folder / "links.json").read_text())
    (still.folder / "links.json").write_text(json.dumps([l for l in links if (l["station"], l["ue"]) != ("B", 1)]))
    # the paths of station B are stored by row, so only links before the missing one are looked at
    r = export_run(still.folder, {**CPU, "links": [0, 10], "station_gain": True}, tmp_path / "out")
    gain = np.load(tmp_path / "out/station_gain.npy")
    assert np.isnan(gain[0, 1, 1]) and not np.isnan(np.delete(gain.ravel(), 3)).any() and any("NaN" in w for w in r["warnings"])


def test_a_dataset(moving, tmp_path):
    torch = pytest.importorskip("torch")
    export_run(moving.folder, {**CPU, "layout": "dataset", "episode_ms": 5, "split": "val"}, tmp_path / "x")
    d, meta = torch.load(tmp_path / "x/val.pt"), json.loads((tmp_path / "x/val_meta.json").read_text())[0]
    assert d["H"].shape == (8, 5, 2, 5, 16) and meta["episodes"][5] == {"station": "B", "start_ms": 105} and meta["axes"][0] == "episode"
    want = strongest_layer(moving.channel(3, 107, passes=(1,)))                                    # station B, user 1, third tick of episode 5
    assert np.allclose(d["H"][5, 2, 1].numpy(), want, rtol=1e-4, atol=1e-12) and d["user_speed_kmh"][5].tolist() == pytest.approx([3.6 * np.hypot(1, 0.5), 7.2])


@pytest.mark.parametrize("request_", [{"paths": True}, {"station_gain": True, "links": [0, 3]}, {"layout": "dataset", "episode_ms": 5}])
def test_a_stopped_export_goes_on(moving, tmp_path, monkeypatch, request_):
    if "layout" in request_:
        pytest.importorskip("torch")
    request_ = {**CPU, **request_}
    monkeypatch.setattr(export, "CHECKPOINT_S", 0)
    monkeypatch.setattr(export, "BATCH", 4)
    whole = export_run(moving.folder, request_, tmp_path / "whole")
    put, left = export._Export._some, [7]

    def until(self, *a):
        left[0] -= 1
        if not left[0]:
            raise KeyboardInterrupt
        put(self, *a)
    monkeypatch.setattr(export._Export, "_some", until)
    with pytest.raises(KeyboardInterrupt):
        export_run(moving.folder, request_, tmp_path / "x")
    assert json.loads((tmp_path / "x/export.json").read_text())["status"] == "error" and exportlock.holder(tmp_path / "x") is None
    record = export_run(moving.folder, request_, tmp_path / "x")
    assert record["status"] == "done" and record["sessions"] == 2 and record["resumed_at"] > 0
    for f in (tmp_path / "whole").iterdir():
        if f.suffix == ".npy":
            assert np.array_equal(np.load(f), np.load(tmp_path / "x" / f.name))
        if f.suffix == ".pt":
            import torch
            assert torch.equal(torch.load(f)["H"], torch.load(tmp_path / "x" / f.name)["H"])
    rows = lambda d: {k: v for f in sorted(d.glob("paths_link0_*")) for k, v in [(f.name, np.load(f)["p1_chain"])]}
    assert np.array_equal(np.concatenate([*rows(tmp_path / "whole").values(), [0]]), np.concatenate([*rows(tmp_path / "x").values(), [0]])) and whole["shape"] == record["shape"]


def test_a_folder_belongs_to_one_export(moving, tmp_path):
    export_run(moving.folder, {**CPU, "links": [0]}, tmp_path / "x")
    assert export_run(moving.folder, {**CPU, "links": [0]}, tmp_path / "x")["status"] == "done"                # nothing left to do
    with pytest.raises(xs.ExportError, match="holds another export"):
        export_run(moving.folder, {**CPU, "links": [1]}, tmp_path / "x")


def test_one_writer_per_folder(moving, tmp_path):
    assert exportlock.holder(tmp_path) is None                               # never exported
    code = f"import sys,time; sys.path.insert(0, {str(Path(exportlock.__file__).parent)!r}); import exportlock as x; f = x.acquire({str(tmp_path)!r}); print(bool(f), flush=True); time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-s", "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "True"
        assert exportlock.holder(tmp_path)["pid"] == p.pid and exportlock.acquire(tmp_path) is None
        with pytest.raises(Busy, match=str(p.pid)):
            export_run(moving.folder, CPU, tmp_path)
    finally:
        p.kill(); p.wait()
    time.sleep(0.1)
    assert exportlock.holder(tmp_path) is None                               # a killed process holds nothing


def test_a_trial_tells_time_and_size(moving, tmp_path):
    t = try_export(moving.folder, {**CPU, "paths": True}, tmp_path / "x")
    assert set(t["link_tick_s"]) == {"A", "B"} and t["path_bytes"] > 100 and len(t["sample"]["db"]) == 5 and [f.name for f in (tmp_path / "x").iterdir()] == ["test.json"]


def test_one_layer_of_a_two_port_user():
    rng = np.random.default_rng(0)
    H = rng.normal(size=(50, 14, 2, 16)) + 1j * rng.normal(size=(50, 14, 2, 16))
    H[0, 0, 1] = 0                                                            # one dead port
    s = np.linalg.svd(H, compute_uv=False)[..., 0]
    assert np.allclose(np.linalg.norm(strongest_layer(H), axis=-1), s, rtol=1e-5) and np.allclose(layer_gain(H), (s ** 2).mean(-1))
    assert np.allclose(layer_gain(H[:, :, :1]), (np.abs(H[:, :, 0]) ** 2).sum(-1).mean(-1))


# ------------------------------------------------------------------------------------------------ an export belongs to one run
def interrupted(run, out, monkeypatch, steps=3):
    """An export of a run into `out`, cut off after some batches."""
    with monkeypatch.context() as m:
        m.setattr(export, "CHECKPOINT_S", 0), m.setattr(export, "BATCH", 4)
        put, left = export._Export._some, [steps]

        def until(self, *a):
            left[0] -= 1
            if not left[0]:
                raise KeyboardInterrupt
            put(self, *a)
        m.setattr(export._Export, "_some", until)
        with pytest.raises(KeyboardInterrupt):
            export_run(run.folder, CPU, out)


def contents(folder):
    return {f.name: f.read_bytes() for f in folder.iterdir()}


@pytest.mark.parametrize("state", ["done", "interrupted"])
def test_an_export_of_another_run_is_neither_returned_nor_continued(tmp_path, monkeypatch, state):
    """Two runs of one shape, asked for in the same way."""
    moving_run(tmp_path / "one" / "m", seed=0), moving_run(tmp_path / "two" / "m", seed=1)
    one, two = Run.open(tmp_path / "one" / "m"), Run.open(tmp_path / "two" / "m")
    for run, when in ((one, "yesterday"), (two, "today")):
        (run.folder / "run.json").write_text(json.dumps({**run.info, "created": when}))
    one, two = Run.open(one.folder), Run.open(two.folder)
    export_run(one.folder, CPU, tmp_path / "x") if state == "done" else interrupted(one, tmp_path / "x", monkeypatch)
    before = contents(tmp_path / "x")
    with pytest.raises(xs.ExportError, match="another run .m, made yesterday"):
        export_run(two.folder, CPU, tmp_path / "x")
    assert contents(tmp_path / "x") == before
    assert export_run(one.folder, CPU, tmp_path / "x")["status"] == "done"
    copy = shutil.copytree(one.folder, tmp_path / "elsewhere" / "m")                               # the same run in another place
    (copy / "run.json").write_text(json.dumps({**one.info, "host": "taken out"}))
    assert export_run(copy, CPU, tmp_path / "x")["status"] == "done"


def test_a_checkpoint_of_another_run_is_not_taken(moving, tmp_path, monkeypatch):
    interrupted(moving, tmp_path / "x", monkeypatch)
    state = json.loads((tmp_path / "x/state.json").read_text())
    (tmp_path / "x/state.json").write_text(json.dumps({**state, "run": "0" * 64}))
    with pytest.raises(xs.ExportError, match="checkpoint .* belongs to another export"):
        export_run(moving.folder, CPU, tmp_path / "x")


def test_a_folder_with_other_files_is_refused_and_left_alone(moving, tmp_path):
    (tmp_path / "x").mkdir(), (tmp_path / "x" / "H_link0.npy").write_bytes(b"somebody's result")
    with pytest.raises(xs.ExportError, match="holds other files .H_link0.npy"):
        export_run(moving.folder, CPU, tmp_path / "x")
    assert contents(tmp_path / "x") == {"H_link0.npy": b"somebody's result"}
    (tmp_path / "y").mkdir(), (tmp_path / "y" / "request.json").write_text("{}"), (tmp_path / "y" / "export.log").write_text("")     # as the viewer begins
    assert export_run(moving.folder, CPU, tmp_path / "y")["status"] == "done"


@pytest.mark.parametrize("damage, says", [
    (lambda x: (x / "H_link1.npy").unlink(), "H_link1.npy is missing"), (lambda x: np.save(x / "H_link1.npy", np.load(x / "H_link1.npy")[:-1]), "bytes instead of"),
    (lambda x: next(x.glob("paths_link0_*")).write_bytes(b"cut off"), "bytes instead of")])
def test_a_finished_export_that_is_damaged_is_not_returned(moving, tmp_path, damage, says):
    export_run(moving.folder, {**CPU, "paths": True}, tmp_path / "x")
    assert export.export_problems(tmp_path / "x") == []
    damage(tmp_path / "x")
    assert says in export.export_problems(tmp_path / "x")[0]
    with pytest.raises(xs.ExportError, match="says it is done, but"):
        export_run(moving.folder, {**CPU, "paths": True}, tmp_path / "x")


def test_an_export_of_another_format_or_shape_is_named(moving, tmp_path):
    export_run(moving.folder, CPU, tmp_path / "x")
    record = json.loads((tmp_path / "x/export.json").read_text())
    assert export.export_problems(tmp_path / "x", {**record, "format": "other/2"}) == ["it has the format 'other/2'; this version reads 'sionna.rt.sim/export/1' only"]
    np.save(tmp_path / "x/H_link1.npy", np.zeros((3, 5, 2, 16)))
    record["sizes"]["H_link1.npy"] = (tmp_path / "x/H_link1.npy").stat().st_size
    assert "holds float64 [3, 5, 2, 16] instead of" in export.export_problems(tmp_path / "x", record)[0]


@pytest.mark.parametrize("damage, says", [
    (lambda f: (f / "run.json").write_text((f / "run.json").read_text().replace('"complete": true', '"complete": false')), "is not finished"),
    (lambda f: next(f.rglob("0000110.npz")).unlink(), "is damaged: .*0000110.npz is missing")])
def test_a_run_with_missing_data_is_not_exported_as_zeros(moving, tmp_path, damage, says):
    damage(moving.folder)
    with pytest.raises(xs.ExportError, match=says):
        export_run(moving.folder, CPU, tmp_path / "x")
    assert json.loads((tmp_path / "x/export.json").read_text())["status"] == "error" and not list((tmp_path / "x").glob("H_*"))


def test_a_still_run_that_lacks_a_pass_is_not_exported(still, tmp_path):
    (still.folder / "raw" / "B_pass1.npz").unlink()
    with pytest.raises(xs.ExportError, match="is damaged: raw/B_pass1.npz is missing"):
        export_run(still.folder, CPU, tmp_path / "x")


# ------------------------------------------------------------------------------------------------ a dataset is there or can be made good
DATASET = {**CPU, "layout": "dataset", "episode_ms": 5, "split": "train"}


@pytest.mark.parametrize("where", ["while saving", "before the record", "before the cleaning"])
def test_a_dataset_survives_a_stop_at_its_end(moving, tmp_path, monkeypatch, where):
    torch = pytest.importorskip("torch")
    export_run(moving.folder, DATASET, tmp_path / "whole")
    save = torch.save

    def cut_off(content, file):
        file.write(b"half of a dataset")
        raise KeyboardInterrupt

    def stop(*a, **how):
        raise KeyboardInterrupt
    with monkeypatch.context() as m:
        if where == "while saving":
            m.setattr(torch, "save", cut_off)
        elif where == "before the record":
            m.setattr(export, "files_of", stop)
        else:
            m.setattr(export._Export, "clean", stop)
        with pytest.raises(KeyboardInterrupt):
            export_run(moving.folder, DATASET, tmp_path / "x")
    names = {f.name for f in (tmp_path / "x").iterdir()}
    assert {"train.H.tmp.npy", "state.json"} <= names and ("train.pt" in names) == (where != "while saving")
    record = export_run(moving.folder, DATASET, tmp_path / "x")
    assert record["status"] == "done" and {f.name for f in (tmp_path / "x").iterdir()} == {"export.json", "train.pt", "train_meta.json"} and torch.save is save
    a, b = (torch.load(tmp_path / x / "train.pt") for x in ("whole", "x"))
    assert torch.equal(a["H"], b["H"]) and torch.equal(a["user_speed_kmh"], b["user_speed_kmh"]) and export.export_problems(tmp_path / "x") == []


def test_an_export_that_does_not_fit_on_the_disk_does_not_begin(moving, tmp_path, monkeypatch):
    p, q = plan_for(moving, DATASET), plan_for(moving, CPU)
    assert p.bytes_peak() == 2 * p.bytes_h() == p.summary()["bytes_peak"] and q.bytes_peak() == q.bytes_h()
    usage = lambda free: lambda path: SimpleNamespace(free=free)
    monkeypatch.setattr(export.shutil, "disk_usage", usage(int(1.5 * p.bytes_h())))
    with pytest.raises(xs.ExportError, match="need .* GB while they are written"):
        export_run(moving.folder, DATASET, tmp_path / "x")
    assert not list((tmp_path / "x").glob("*.npy"))
    monkeypatch.setattr(export.shutil, "disk_usage", usage(2 * p.bytes_h()))
    assert export_run(moving.folder, DATASET, tmp_path / "y")["status"] == "done"


@pytest.mark.parametrize("solve_ms, step", [(0.4, 1.2), (0.25, 1), (2.5, 2.5)])
def test_the_step_that_is_not_named_fits_the_run(tmp_path, solve_ms, step):
    moving_run(tmp_path / "m", solve_ms=solve_ms)
    run = Run.open(tmp_path / "m")
    p = plan_for(run, CPU)
    assert p.step_ms == step and np.allclose(np.diff(p.ticks), step) and set(p.ticks) <= set(run.times_ms.tolist())
    record = export_run(run.folder, {**CPU, "links": [0], "paths": True}, tmp_path / "x")
    assert record["ticks"]["step_ms"] == step and np.allclose(np.load(tmp_path / "x/H_link0.npy")[2], run.channel(0, p.ticks[2], passes=(1, 3)), rtol=1e-5, atol=1e-14)
    if solve_ms == 0.4:
        with pytest.raises(xs.ExportError, match="multiple of the 0.4 ms"):
            plan_for(run, {"step_ms": 1})
