"""Export of tracked runs: the parts that need no run and no GPU. The whole tool is tested on a run by the RT viewer
(rt_viewer tests/test_track.py: an export equals the page's channel)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "tools")]
from rtlib import exportspec as xs  # noqa: E402
from track_export import strongest_layer  # noqa: E402

ELEM = {"vertical_spacing": 0.5, "horizontal_spacing": 0.5}
INFO = {"frequency_hz": 3.5e9, "time": {"start_ms": 0, "stop_ms": 2000}, "pass_status": {"pass1": "tracked", "pass2": "scatterers"},
        "system": {"panel": {"num_rows": 4, "num_cols": 8, **ELEM, "pattern": "tr38901", "polarization": "V"},
                   "ue": {"num_rows": 1, "num_cols": 1, **ELEM, "pattern": "iso", "polarization": "V"}}}
LINKS = [{"id": 2 * u + s, "station": "AB"[s], "ue": u} for u in range(3) for s in range(2)]
STATIONS = [{"name": n, "orientation": [0.1, 0.2, 0.0], "traced_ports": {"pass2": {"polarization": "V"}}} for n in "AB"]
OBJECTS = {"0": {"material": "brick_wall~override"}, "1": {"material": "glass"}}
plan = lambda **spec: xs.plan(INFO, LINKS, STATIONS, OBJECTS, spec)


def test_strongest_layer_is_the_first_singular_direction():
    rng = np.random.default_rng(0)
    H = rng.normal(size=(50, 2, 64)) + 1j * rng.normal(size=(50, 2, 64))
    H[0, 1] = 0                                                       # one dead port
    s = np.linalg.svd(H, compute_uv=False)[:, 0]
    assert np.allclose(np.linalg.norm(strongest_layer(H), axis=-1), s, rtol=1e-5)


def test_defaults_and_dataset_order():
    p = plan()
    assert p.shape == [2001, 14, 1, 32] and p.diffuse == "none" and p.filters is None and len(p.links) == 6
    d = plan(layout="dataset", settings={"bs": {"polarization": "cross"}, "ue": {"polarization": "cross"}})
    assert d.shape == [4, 1000, 3, 14, 64] and plan(layout="dataset", user_ports="both", settings={"ue": {"polarization": "cross"}}).shape == [4, 1000, 3, 14, 2, 32] and len(d.ticks) == 2000     # the odd last tick belongs to no episode
    assert [e["station"] for e in d.episodes] == ["A", "A", "B", "B"] and [l["ue"] for l in d.users["B"]] == [0, 1, 2]


def test_filters_keep_what_the_page_shows():
    p = plan(diffuse="full", filters={"classes": ["specular", "diffuse"], "materials_off": ["brick_wall"]})
    types = np.array([[0, 0], [1, 0], [1, 1], [1, 2], [8, 1]], np.uint8)
    objects = np.array([[-1, -1], [1, -1], [1, 0], [1, 1], [1, 1]])
    assert p.keep(types, objects, xs.material_names(OBJECTS)).tolist() == [False, True, False, True, False]
    assert plan(diffuse="full", filters={"classes": ["los"]}).diffuse == "none"        # nothing of it would be kept


@pytest.mark.parametrize("spec, says", [
    ({"settings": {"bs": {"polarisation": "V"}}}, "did you mean polarization"),
    ({"settings": {"bs": {"vertical_spacing": -1}}}, "vertical_spacing must lie"),
    ({"settings": {"bs": {"num_rows": 5000}}}, "at most 64"),
    ({"settings": {"freq": {"num_prb": 4000}}}, "at most 275"),
    ({"settings": {"freq": {"scs_khz": 7}}}, "scs_khz must be one of"),
    ({"settings": {"motion": {}}}, "unknown field settings.motion"),
    ({"filters": {"clases": ["los"]}}, "did you mean classes"),
    ({"stepms": 2}, "unknown field stepms"),
])
def test_a_misspelt_or_impossible_request_is_refused(spec, says):
    with pytest.raises(xs.ExportError, match=says):
        plan(**spec)


def test_one_writer_per_export_folder(tmp_path):
    from rtlib import exportlock as xl
    assert xl.holder(tmp_path) is None                                # never exported
    code = f"import sys,time; sys.path.insert(0, {str(CODE)!r}); from rtlib import exportlock as x; f = x.acquire({str(tmp_path)!r}); print(bool(f), flush=True); time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-s", "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "True"
        assert xl.holder(tmp_path)["pid"] == p.pid and xl.acquire(tmp_path) is None
    finally:
        p.kill(); p.wait()
    assert xl.holder(tmp_path) is None                                # a killed process holds nothing
    f = xl.acquire(tmp_path)
    assert f is not None
    f.close()
