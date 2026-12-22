"""The job file: production jobs pass, every kind of mistake is named before a run starts. No Sionna, no GPU."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtlib import jobspec as js  # noqa: E402

SCENE = {"version": "v1", "detail": "simple", "clutter": True, "rt_dir": "rt"}
STATIC = js.new_static("a_run", "channels/x/links.json", SCENE)
TRACKED = js.new_tracked("a_run", "w", 0, 1000, SCENE)


def test_production_jobs_have_no_problem():
    assert js.problems(STATIC) == [] and js.problems(TRACKED) == []
    assert not js.is_tracked(STATIC) and js.is_tracked(TRACKED)
    assert js.system({}) == {"carrier_hz": 3.5e9, "num_prb": 106, "scs_hz": 15e3, "rbg_size": 8}


@pytest.mark.parametrize("job, change, says", [
    (TRACKED, {"vary_sed": True}, "did you mean vary_seed"),
    (TRACKED, {"probes": "x"}, "unknown field probes"),
    (TRACKED, {"window": {"start_ms": 50, "stop_ms": 900}}, "multiple of preview_ms"),
    (TRACKED, {"window": {"start_ms": 0}}, "window needs"),
    (TRACKED, {"diffuse_discovery_ms": 15}, "multiple of discovery_ms"),
    (STATIC, {"probes": None}, "probes is missing"),
    (STATIC, {"system": {"panel": {"polarisation": "V"}}}, "did you mean polarization"),
    (STATIC, {"system": {"num_prb": 5000}}, "num_prb 1-275"),
    (STATIC, {"system": {"carrier_hz": 3.5}}, "not a carrier"),
    (STATIC, {"pass1": {"max_dept": 6}}, "did you mean max_depth"),
    (STATIC, {"name": "a/b"}, "plain name"),
    (STATIC, {"pass1": None, "pass2": None}, "give pass1"),
])
def test_mistakes_are_named(job, change, says):
    assert any(says in p for p in js.problems({**job, **change})), js.problems({**job, **change})


def test_missing_files_are_named(tmp_path):
    (tmp_path / ".rtsite").write_text('{"site": "x"}')
    for job in (STATIC, TRACKED):
        bad = js.problems(job, tmp_path)
        assert len(bad) == 2 and "the scene does not exist" in bad[0]


def test_a_bad_job_stops_the_runner(tmp_path):
    f = tmp_path / "j.json"
    f.write_text('{"name": "x", "world": {}}')
    with pytest.raises(SystemExit, match="cannot run"):
        js.load(f)


@pytest.mark.parametrize("change, says", [({"blockage": "soft"}, "cut or knife_edge"), ({"launch_max": 0}, "from 1 to 16"),
                                          ({"launch_max": 3, "vary_seed": False}, "needs vary_seed"), ({"launch_max": 3}, None), ({"blockage": "knife_edge"}, None)])
def test_new_choices_of_a_tracked_run(change, says):
    bad = js.problems({**TRACKED, **change})
    assert bad == [] if says is None else any(says in b for b in bad), bad
