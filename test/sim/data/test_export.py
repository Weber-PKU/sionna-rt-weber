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


# ------------------------------------------------------------------------------------------------ antennas made of elements
PHONE = {"elements": [{"position": [0.07, 0.03, 0], "orientation_deg": [25, 0, 90], "pattern": "handheld"}, {"position": [-0.07, 0, 0], "pattern": "patch", "polarization": "VH"},
                      {"position": [0, -0.03, 0], "orientation_deg": [-90, 0, 90], "pattern": "handheld", "gain_db": -3}]}


def test_an_export_equals_the_channel_for_any_antenna(moving, still, tmp_path):
    for run, at in ((moving, 107), (still, 0)):
        settings = {"ue": PHONE, "bs": {"num_rows": 2}, "stations": {"B": {"elements": [{"polarization": "RL"}], "orientation_deg": [10, 0, 0]}}}
        r = export_run(run.folder, {**CPU, "settings": settings, "station_gain": True}, tmp_path / f"out_{run.folder.name}")
        ports = lambda s: 2 if s == "B" else 2 * run.antennas()[0].num_cols * 2
        assert r["shape"][2:] == [4, None] and r["antennas"]["stations"]["B"]["elements"][0]["polarization"] == "RL" and r["antennas"]["ue"]["unit"] == "m"
        for l in run.links:
            H = np.load(tmp_path / f"out_{run.folder.name}" / f"H_link{l['id']}.npy")
            bs, turn = ({"elements": [{"polarization": "RL"}]}, np.radians([10, 0, 0])) if l["station"] == "B" else ({"num_rows": 2}, None)
            want = run.channel(l["id"], at, bs=bs, ue=PHONE, bs_orientation=turn, passes=(1,))
            assert H.shape[1:] == want.shape == (5, 4, ports(l["station"])) and np.allclose(H[at - 100 if run is moving else 0], want, rtol=1e-5, atol=1e-12)
        assert export_run(run.folder, {**CPU, "settings": settings, "station_gain": True}, tmp_path / f"out_{run.folder.name}")["finished"] == r["finished"]   # found whole


def test_a_dataset_of_users_with_many_ports(moving, tmp_path):
    torch = pytest.importorskip("torch")
    request = {**CPU, "layout": "dataset", "episode_ms": 5, "settings": {"ue": {"num_rows": 2, "num_cols": 2, "polarization": "VH"}}}
    export_run(moving.folder, request, tmp_path / "one")
    export_run(moving.folder, {**request, "user_ports": "both"}, tmp_path / "all")
    one, every = (torch.load(tmp_path / f / "test.pt")["H"].numpy() for f in ("one", "all"))
    assert one.shape == (8, 5, 2, 5, 16) and every.shape == (8, 5, 2, 5, 8, 16)
    assert np.allclose(np.linalg.norm(one, axis=-1), np.linalg.svd(every, compute_uv=False)[..., 0], rtol=1e-4)


@pytest.mark.parametrize("settings, more, says", [
    ({"ue": {"elements": [{}], "num_rows": 2}}, {}, "leave out num_rows"), ({"ue": {"elements": []}}, {}, "ue: an antenna needs"), ({"bs": {"elements": [{"pattern": "nope"}]}}, {}, r"bs.elements\[0\].pattern"),
    ({"bs": {"pattern": "cos41"}}, {}, "bs.pattern"), ({"ue": {"unit": "m"}}, {}, "belongs to a list"), ({"stations": {"Z": {}}}, {}, "stations.Z"), ({"stations": {"A": {"rows": 1}}}, {}, "stations.A.rows"),
    ({"stations": {"B": {"num_rows": 1}}}, {"layout": "dataset", "episode_ms": 5}, "same number of ports"), ({"bs": {"polarization": "R"}}, {"diffuse": "full"}, "linear"),
    ({"stations": {"B": {"polarization": "H"}}}, {"diffuse": "preview"}, "station B"), ({"ue": {"orientation_deg": [float("nan"), 0, 0]}}, {}, "three angles"),
    ({"bs": {"orientation_deg": [True, 0, 0]}}, {}, "three angles"), ({}, {"step_ms": float("inf")}, "multiple of"),
    ({"bs": {"elements": [{"polarization": "V"}, {"polarization": "H"}]}}, {"diffuse": "full", "paths": True}, "one table"),
])
def test_antennas_that_are_refused(moving, settings, more, says):
    with pytest.raises(xs.ExportError, match=says):
        plan_for(moving, {"settings": settings, **more})


def test_a_single_run_channel_keeps_all_elements(moving):
    """Rows and columns asked for at the user were once dropped without a word."""
    assert moving.channel(0, 105, ue={"num_rows": 2, "num_cols": 2, "polarization": "VH"}, passes=(1,)).shape == (5, 8, 16)


def test_an_antenna_may_be_turned_where_it_is_described(moving):
    for ue in (PHONE, {"num_rows": 2, "polarization": "VH"}):
        H = moving.channel(0, 105, ue={**ue, "orientation_deg": [10, 20, 30]}, passes=(1,))
        assert np.array_equal(H, moving.channel(0, 105, ue=ue, ue_orientation=np.radians([10, 20, 30]), passes=(1,)))
    with pytest.raises(ValueError, match="orientation once"):
        moving.channel(0, 105, ue={"orientation_deg": [1, 2, 3]}, ue_orientation=[0, 0, 0], passes=(1,))


def test_tables_of_stored_diffuse_paths_need_no_fitting_antenna(moving, tmp_path):
    request = {**CPU, "channels": False, "paths": True, "diffuse": "preview", "t1_ms": 103, "settings": {"bs": {"polarization": "V"}}}
    assert export_run(moving.folder, request, tmp_path / "x")["status"] == "done"


def test_only_stations_with_tables_need_one_kind_of_element(moving):
    two = {"elements": [{"polarization": "V"}, {"polarization": "H"}]}
    request = {"links": [0], "paths": True, "diffuse": "full", "station_gain": True}
    assert plan_for(moving, {**request, "settings": {"stations": {"B": two}}}).others
    with pytest.raises(xs.ExportError, match="one table"):
        plan_for(moving, {**request, "settings": {"stations": {"A": two}}})


def test_a_dataset_names_the_rows_of_its_own_stations(moving, tmp_path):
    pytest.importorskip("torch")
    B = [l["id"] for l in moving.links if l["station"] == "B"]
    for own, says in (({"num_rows": 2, "num_cols": 4}, (2, 4)), ({"elements": [{}]}, (None, None))):
        out = tmp_path / str(len(own))
        export_run(moving.folder, {**CPU, "links": B, "layout": "dataset", "episode_ms": 5, "settings": {"stations": {"B": own}}}, out)
        meta = json.loads((out / "test_meta.json").read_text())[0]
        assert (meta["bs_rows"], meta["bs_cols"]) == says and ("elements" in meta["bs_array"]) == ("elements" in own) and meta["bs_array"].get("num_rows") == says[0]


def test_what_a_refusal_advises_is_possible(moving):
    with pytest.raises(xs.ExportError, match="choose diffuse: none$"):
        plan_for(moving, {"diffuse": "preview", "settings": {"bs": {"polarization": "RL"}}})


def test_an_export_of_an_earlier_version_is_recognised(moving, tmp_path):
    done = export_run(moving.folder, {**CPU, "links": [0]}, tmp_path / "x")
    file = tmp_path / "x/export.json"
    file.write_text(json.dumps({**done, "antennas": {**done["antennas"], "port_order": "in other words"}}))
    assert export_run(moving.folder, {**CPU, "links": [0]}, tmp_path / "x")["finished"] == done["finished"]


@pytest.mark.parametrize("turn", [[float("nan"), 0, 0], [True, 0, 0], [1, 2]])
def test_a_channel_refuses_angles_that_are_none(moving, turn):
    with pytest.raises(ValueError, match="3 numbers"):
        moving.channel(0, 105, ue={"orientation_deg": turn}, passes=(1,))


@pytest.mark.parametrize("antenna, says", [({"vertical_spacing": -5.0}, "vertical_spacing"), ({"orientation_deg": "NOT"}, "three angles"), ({"num_rows": 65}, "num_rows"), ({"elements": [{}], "colour": 1}, "colour")])
def test_an_antenna_is_checked_apart_from_a_run(antenna, says):
    assert xs.check_antenna({"num_rows": 2, "orientation_deg": [1, 2, 3]}, 3.5e9)["num_rows"] == 2 and xs.check_antenna({"elements": [{}]}, 3.5e9)
    with pytest.raises(xs.ExportError, match=says):
        xs.check_antenna(antenna, 3.5e9)


def test_a_checked_antenna_serves_everywhere(moving):
    for ask in ({"num_rows": 2.0, "num_cols": None}, {"elements": [{}, {"position": [0, 0.1, 0]}], "pattern": None, "orientation_deg": [1, 2, 3]}):
        ready = xs.check_antenna(ask, 3.5e9)
        assert moving.channel(0, 105, ue=ready, passes=(1,)).shape[1] == moving.channel(0, 105, ue=ask if "elements" in ask else ready, passes=(1,)).shape[1] >= 2
    for bad in ({"polarization": []}, {"num_rows": 10 ** 400}, {"orientation_deg": [1e7, 0, 0]}, {"elements": [{}], "unit": ""}):
        with pytest.raises(xs.ExportError):
            xs.check_antenna(bad, 3.5e9)


def test_a_huge_array_is_refused_before_room_is_made(moving, monkeypatch):
    monkeypatch.setattr(np, "zeros", lambda shape, *a, **k: pytest.fail(f"asked for {shape}"))
    for times in ([105], []):
        with pytest.raises(ValueError, match="4096 elements at most"):
            moving.channel(0, times, ue={"num_rows": 10 ** 9}, passes=(1,))


@pytest.mark.parametrize("request_, says", [({"settings": {"ue": {"elements": [{"gain_db": float("nan")}]}}}, r"gain_db must be a finite"), ({"step_ms": float("inf")}, "step_ms must be a finite"),
                                            ({"settings": {"ue": {"elements": np.array([{"gain_db": np.nan}], dtype=object)}}}, "gain_db must be a finite")])
def test_numbers_that_no_file_holds_are_refused(moving, tmp_path, request_, says):
    with pytest.raises(xs.ExportError, match=says):
        export_run(moving.folder, {**CPU, **request_}, tmp_path / "x")


def test_a_channel_refuses_radians_that_are_none(moving):
    for k in ("ue_orientation", "bs_orientation"):
        with pytest.raises(ValueError, match="three angles"):
            moving.channel(0, 105, passes=(1,), **{k: [float("nan"), 0, 0]})
        with pytest.raises(ValueError, match="three angles"):
            moving.channel(0, 105, passes=(1,), **{k: [True, 0, 0]})


def test_a_dataset_does_not_mix_two_ways_to_make_a_layer(moving, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    request = {**CPU, "layout": "dataset", "episode_ms": 5}
    monkeypatch.setattr(export, "CHECKPOINT_S", 0), monkeypatch.setattr(export, "BATCH", 4)
    put, left = export._Export._some, [4]

    def until(self, *a):
        left[0] -= 1
        if not left[0]:
            raise KeyboardInterrupt
        put(self, *a)
    monkeypatch.setattr(export._Export, "_some", until)
    with pytest.raises(KeyboardInterrupt):
        export_run(moving.folder, request, tmp_path / "x")
    file = tmp_path / "x/export.json"
    record = json.loads(file.read_text())
    assert record.pop("layer") == export.LAYER
    file.write_text(json.dumps(record))                                          # as an earlier version left it
    with pytest.raises(xs.ExportError, match="one layer"):
        export_run(moving.folder, request, tmp_path / "x")


def test_what_is_not_used_needs_not_fit(moving):
    """A filter that keeps no diffuse path, and a station that no chosen user is linked to."""
    ring = {"bs": {"polarization": "R"}}
    for filters in ({"classes": ["los"]}, {"depths": [0]}):
        assert plan_for(moving, {"diffuse": "preview", "filters": filters, "settings": ring}).diffuse == "none"
    moving.links = [l for l in moving.links if l["station"] == "A"]
    assert plan_for(moving, {"diffuse": "preview", "station_gain": True, "settings": {"stations": {"B": {"polarization": "R"}}}}).gain_stations == ["A", "B"]


def test_the_antennas_of_stations_that_are_only_measured(moving, tmp_path):
    r = export_run(moving.folder, {**CPU, "links": [0], "t1_ms": 101, "station_gain": True, "settings": {"bs": {"num_rows": 3, "orientation_deg": [40, 0, 0]}, "stations": {"A": {"num_rows": 1}}}}, tmp_path / "x")
    assert r["antennas"]["station"]["num_rows"] == 1 and r["antennas"]["station_orientation_rad"] is None
    assert r["station_gain"]["antennas"]["B"]["num_rows"] == 3 and r["station_gain"]["antennas"]["B"]["orientation_rad"][0] == pytest.approx(np.radians(40))


def test_an_export_that_never_began_may_be_asked_again(moving, tmp_path):
    pytest.importorskip("torch")
    request, block = {**CPU, "layout": "dataset", "episode_ms": 5}, next((moving.folder / "paths").rglob("*.npz"))
    block.rename(block.with_suffix(".away"))
    with pytest.raises(Exception):
        export_run(moving.folder, request, tmp_path / "x")
    block.with_suffix(".away").rename(block)
    assert export_run(moving.folder, request, tmp_path / "x")["status"] == "done"


def test_a_run_without_diffuse_paths_does_not_mind_a_filter_without_them(moving):
    moving.info["passes"] = {k: v for k, v in moving.info["passes"].items() if k != 2} if isinstance(moving.info["passes"], dict) else [n for n in moving.info["passes"] if n != 2]
    assert plan_for(moving, {"diffuse": "preview", "filters": {"classes": ["los"]}}).diffuse == "none"
    with pytest.raises(xs.ExportError, match="no diffuse pass"):
        plan_for(moving, {"diffuse": "preview"})


# ------------------------------------------------------------------------------------------------ sites with sectors
def _site(folder):
    """The run in `folder` with its two stations as the sectors of a site M, both at one point."""
    file = folder / "stations.json"
    a, b = json.loads(file.read_text())
    file.write_text(json.dumps([{**a, "site": "M", "sector": 2}, {**b, "position": a["position"], "site": "M", "sector": 1}]))
    return folder


@pytest.mark.parametrize("make, request_", [(moving_run, {"t1_ms": 112}), (still_run, {}), (moving_run, {"t1_ms": 112, "settings": {"stations": {"A": {"num_rows": 1, "num_cols": 1}}}})])
def test_joined_sectors_are_the_sectors_side_by_side(tmp_path, make, request_):
    make(tmp_path / "r")
    folder, request_ = _site(tmp_path / "r"), {**CPU, **request_, "station_gain": True, "paths": True}
    apart, joined = export_run(folder, request_, tmp_path / "a"), export_run(folder, {**request_, "join_sectors": True}, tmp_path / "j")
    sector = {l["id"]: l["station"] for l in apart["links"]}
    H, both = ({l["id"]: np.load(tmp_path / f / r["files"]["H"][str(l["id"])]) for l in r["links"]} for f, r in (("a", apart), ("j", joined)))
    assert len(joined["links"]) == len(apart["links"]) / 2 and {l["station"] for l in joined["links"]} == {"M"}
    for l in joined["links"]:
        first, second = l["sectors"]
        assert [sector[first], sector[second]] == ["B", "A"]                                                       # B is sector 1
        assert l["id"] == first and np.array_equal(both[l["id"]], np.concatenate([H[first], H[second]], -1))
    assert [s["station"] for s in joined["joined_sectors"]["M"]] == ["B", "A"] and "joined_sectors" not in apart
    gain, ports = np.load(tmp_path / "j/station_gain.npy"), [s["ports"] for s in joined["joined_sectors"]["M"]]
    assert joined["station_gain"]["stations"] == ["M"] and np.allclose(gain[..., 0], np.load(tmp_path / "a/station_gain.npy") @ (np.array(ports[::-1]) / sum(ports)))
    assert joined["files"]["paths"].keys() == apart["files"]["paths"].keys()                                      # tables stay apart


def test_a_dataset_of_joined_sectors_combines_the_user_over_all_ports(tmp_path):
    import torch
    moving_run(tmp_path / "r")
    folder, request_ = _site(tmp_path / "r"), {**CPU, "layout": "dataset", "episode_ms": 8, "join_sectors": True}
    record = export_run(folder, request_, tmp_path / "one")
    whole = torch.load(tmp_path / "one/test.pt")["H"].numpy()
    ports = export_run(folder, {**request_, "user_ports": "both"}, tmp_path / "two")
    each = torch.load(tmp_path / "two/test.pt")["H"].numpy()
    assert record["shape"] == [2, 8, 2, 5, 32] and ports["shape"] == [2, 8, 2, 5, 2, 32]
    assert np.allclose(whole[1, 3, 1], strongest_layer(each[1, 3, 1]), atol=1e-12)
    meta = json.loads((tmp_path / "one/test_meta.json").read_text())[0]
    assert meta["episodes"][0]["station"] == "M" and [s["ports"] for s in meta["joined_sectors"]["M"]] == [16, 16] and meta["bs_rows"] is None and meta["station_gain"]["stations"] == ["M"]


def test_joining_needs_whole_sites(tmp_path):
    moving_run(tmp_path / "r")
    with pytest.raises(xs.ExportError, match="no site with several sectors"):
        plan_for(Run.open(tmp_path / "r"), {"join_sectors": True})
    run = Run.open(_site(tmp_path / "r"))
    with pytest.raises(xs.ExportError, match="user 0 is chosen at some sectors of M only; choose its link to A as well"):
        plan_for(run, {"join_sectors": True, "links": [1, 2, 3]})
    p = plan_for(run, {"join_sectors": True, "links": [2, 3]})
    assert p.shape == [20, 5, 2, 32] and p.summary()["facts"]["station_ports"] == 32 and p.bytes_h() == 8 * 20 * 5 * 2 * 32


@pytest.mark.parametrize("more", [{}, {"layout": "dataset", "episode_ms": 5}])
def test_a_joined_export_that_was_stopped_ends_with_the_same_files(tmp_path, monkeypatch, more):
    moving_run(tmp_path / "r")
    folder, request_ = _site(tmp_path / "r"), {**CPU, "join_sectors": True, "station_gain": True, **more}
    export_run(folder, request_, tmp_path / "whole")
    monkeypatch.setattr(export, "CHECKPOINT_S", 0)
    monkeypatch.setattr(export, "BATCH", 3)
    some, calls = export._Export._some, []

    def stops(self, *args):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return some(self, *args)
    monkeypatch.setattr(export._Export, "_some", stops)
    with pytest.raises(KeyboardInterrupt):
        export_run(folder, request_, tmp_path / "cut")
    record = export_run(folder, request_, tmp_path / "cut")
    assert record["sessions"] == 2
    for name in export.files_of(record):
        if name.endswith(".npy"):
            assert np.array_equal(np.load(tmp_path / "cut" / name), np.load(tmp_path / "whole" / name), equal_nan=True)
        elif name.endswith(".pt"):
            import torch
            one, two = (torch.load(tmp_path / f / name) for f in ("cut", "whole"))
            assert torch.equal(one["H"], two["H"]) and torch.equal(one["station_gain"], two["station_gain"])


def test_a_user_without_a_link_to_every_sector_has_no_gain_from_the_site(tmp_path):
    """Two sites; the user has no link to one sector of the second. Only the first is exported, and station_gain says NaN there, not nonsense."""
    still_run(tmp_path / "r")
    run = Run.open(_site(tmp_path / "r"))
    a, b = run.stations.values()
    stations = [a, b, {**a, "name": "C", "site": "N", "sector": 1}, {**b, "name": "D", "site": "N", "sector": 2}]
    links = [{"id": k, "ue": 0, "station": s} for k, s in enumerate("ABC")]
    p = xs.plan(run.info, links, stations, run.objects, {**CPU, "join_sectors": True, "station_gain": True, "links": [0, 1]})
    assert [[(s, len(x)) for s, x in cell] for cell in export._by_cell(p)] == [[("B", 1), ("A", 1)], [("C", 1), ("D", 0)]]
    gain = export.StationGain(p, tmp_path, False)
    assert p.gain_cells == ["M", "N"] and gain.G[0].tolist()[0][0] == 0 and np.isnan(gain.G[0, 0, 1])
    gain.close()
    one = lambda ue, station: SimpleNamespace(link={"id": 9, "ue": ue, "station": station}, time=0, H=np.ones((5, 2, 16)))
    assert [c.link["ue"] for c in export._as_one("N", [[one(0, "C"), one(1, "C")], [one(1, "D")]])] == [1] and export._as_one("N", [[one(0, "C")], []]) == []


def test_a_site_and_a_station_of_one_name_cannot_be_joined(tmp_path):
    moving_run(tmp_path / "r")
    file = tmp_path / "r/stations.json"
    a, b = json.loads(file.read_text())
    file.write_text(json.dumps([{**a, "site": "B", "sector": 1}, b]))
    with pytest.raises(xs.ExportError, match="B is the name of a site and of a station"):
        plan_for(Run.open(tmp_path / "r"), {"join_sectors": True})
