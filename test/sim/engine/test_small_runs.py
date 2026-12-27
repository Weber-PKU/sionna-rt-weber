"""Runs in a yard of a floor, a wall and a pane of glass: what a run keeps to be solved again, and links without a path."""
import json
import shutil

import numpy as np
import pytest
from small_scenes import plate, scene_file, walls

from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator
from sionna.rt.sim.data.check import check_run
from sionna.rt.sim.data.jobspec import Job
from sionna.rt.sim.data.resolve import Resolver
from sionna.rt.sim.data.run import Run
from sionna.rt.sim.engine.launch import Launcher
from sionna.rt.sim.engine import moving
from sionna.rt.sim.engine.run import FINISHED, PAUSED, run_job
from sionna.rt.sim.engine.trial import Trials
from sionna.rt.sim.propagation.materials import entry_law, load_library
from sionna.rt.sim.world.scene import load_scene

pytestmark = pytest.mark.slow
PASS1 = {"max_depth": 2, "samples_per_src": 500_000, "diffraction": False, "seed": 7}
PASS3 = {**PASS1, "refraction": True, "samples_per_src": 2_000_000, "transmit_entries": ["glass_shelter"]}


@pytest.fixture(scope="module")
def yard(tmp_path_factory) -> dict:
    """The fields that all jobs here share: a user walks from the open to behind the pane, and its path to the station then crosses a
    crown."""
    folder = tmp_path_factory.mktemp("yard")
    surfaces = {"floor": (plate(folder, "floor", [-30, -30, 0], [60, 0, 0], [0, 60, 0]), "concrete_ground"),
                "wall": (plate(folder, "wall", [-20, 8, 0], [40, 0, 0], [0, 0, 6]), "concrete_wall"),
                "pane": (plate(folder, "pane", [4, -5, 0], [0, 4, 0], [0, 0, 3]), "glass_shelter")}
    (folder / "crowns.json").write_text(json.dumps({"trees": [{"crown": {"center": [0, -1.2, 3], "radii": [2, 1, 1.5]}}]}))
    return {"scene": {"file": scene_file(folder, surfaces)},
            "stations": [{"name": "A", "position": [-8, 0, 4], "azimuth_deg": 0.0, "downtilt_deg": 0.0}], "pass1": PASS1,
            "foliage": {"model": "crowns", "crowns": str(folder / "crowns.json")}}


@pytest.fixture(scope="module")
def moving_job(yard) -> Job:
    walk = {"ue": 0, "start": [8, 0.6, 1.5], "end": [8, -3.4, 1.5], "speed": 40.0}
    return Job({**yard, "name": "yard", "world": {"kind": "tracks", "tracks": [walk]}, "window": {"start_ms": 0, "stop_ms": 100},
                "pass3": PASS3, "material_overrides": {"concrete_wall": {"model": {"law": [40.0, 0, 5.0, 0]}}},
                "discovery_ms": 10, "lookahead_ms": 20, "preview_ms": 20, "block_ms": 50})


def test_a_run_is_solved_again_with_all_that_shaped_it(moving_job, tmp_path):
    """From its folder alone: with the material that the job changed, with the crown, which weakens every path once and not twice, and in
    the third pass with what may transmit."""
    assert run_job(moving_job, tmp_path / "run") == FINISHED
    run = Run.open(tmp_path / "run")
    assert run.info["material_overrides"] and run.info["modifiers"][0]["crowns"] == 1
    again, crossed, lossless = Resolver(run), 0, 10 ** (-1.3 / 20)
    for t in (0, 40, 100):
        for number in (1, 3):
            stored = run.store.paths_at(0, t, passes=(number,))
            if not len(stored["chain"]):
                continue
            solved = again.solve("A", number, stored["chain"], t)
            order = np.argsort(solved["chain"]), np.argsort(stored["chain"])
            assert np.array_equal(solved["chain"][order[0]], stored["chain"][order[1]])
            assert np.allclose(solved["a"][order[0]], stored["a"][order[1]], rtol=2e-3, atol=1e-3 * np.abs(stored["a"]).max())
            crossed += number == 3
    assert crossed and check_run(tmp_path / "run")["verdict"] == "pass"
    free = 0.0856549880 / (4 * np.pi * np.linalg.norm([16, 3.4, 2.5]))                              # amplitude over the straight way at 3.5 GHz
    through = run.store.paths_at(0, 100, passes=(3,))
    straight = np.abs(through["a"][np.argmin(through["tau"])]).max()
    assert straight < 0.8 * free * lossless                                                          # the crown and the pane lie on it


def test_a_trial_of_the_third_pass_is_a_whole_run(moving_job, tmp_path):
    """It says what may transmit, as a check of it asks for, and no pass takes more rays than the trial was given."""
    answer = Trials(tmp_path).answer({"job": moving_job.fields, "t_ms": 100, "rays": 1_000_000, "links": [["A", 0]]})
    assert answer["ok"], answer
    run = Run.open(answer["run"])
    third = run.raw("A", 3)
    assert third.valid.any() and third.meta["transmission"]["allowed_object_ids"] and third.meta["trace"]["samples_per_src"] == 1_000_000
    assert check_run(answer["run"], gpu=False)["verdict"] == "pass"


@pytest.mark.parametrize("kind", ["still", "moving"])
def test_links_may_be_asked_for_in_any_order(yard, tmp_path, kind):
    """The rows of the paths belong to the links of links.json, whatever the order of the request."""
    where = [[5.0, 1.0, 1.5], [7.0, 2.0, 1.5], [9.0, 3.0, 1.5]]
    two = [*yard["stations"], {**yard["stations"][0], "name": "B", "position": [-6, 3, 5]}]
    users = {"points": where} if kind == "still" else {"window": {"start_ms": 0, "stop_ms": 10}, "world": {
        "kind": "tracks", "tracks": [{"ue": k, "start": p, "end": [p[0] + 1, *p[1:]], "speed": 1.0} for k, p in enumerate(where)]}}
    job = Job({**yard, "name": "order", "stations": two, **users})
    answer = Trials(tmp_path).answer({"job": job.fields, "t_ms": 0, "rays": 100_000, "links": [["B", 2], ["A", 2], ["B", 0], ["A", 0], ["B", 1]]})
    assert answer["ok"], answer
    run = Run.open(answer["run"])
    for station, wanted in (("A", [0, 2]), ("B", [0, 1, 2])):
        links, raw = [l for l in run.links if l["station"] == station], run.raw(station, 1)
        assert sorted(l["ue"] for l in links) == wanted and np.allclose(raw.meta["rx_positions"], [l["position"] for l in links])
        for row, link in enumerate(links):
            away = np.linalg.norm(np.subtract(link["position"], run.stations[station]["position"])) / 299792458.0
            assert raw.tau[row][raw.valid[row]].min() == pytest.approx(away, rel=1e-5)                                 # the direct path


def test_a_station_that_reaches_nobody(yard, tmp_path):
    """One user in a hut without windows: the run and the trial say "no path", and do not break."""
    surfaces = {"floor": (plate(tmp_path, "floor", [-30, -30, 0], [60, 0, 0], [0, 60, 0]), "concrete_ground"),
                "hut": (walls(tmp_path, "hut", [(4, -1), (6, -1), (6, 1), (4, 1), (4, -1)], 3.0), "concrete_wall"),
                "roof": (plate(tmp_path, "roof", [3.5, -1.5, 3], [3, 0, 0], [0, 3, 0]), "concrete_wall")}
    job = Job({**yard, "name": "hut", "scene": {"file": scene_file(tmp_path, surfaces)}, "points": [[5.0, 0.0, 1.5]]})
    assert run_job(job, tmp_path / "run") == FINISHED
    h, figures = np.load(tmp_path / "run/H.npy"), json.loads((tmp_path / "run/metrics.json").read_text())
    assert h.shape[0] == 1 and not h.any() and figures[0]["n_paths"] == 0
    assert all(figures[0][k] is None for k in ("path_gain_db", "k_factor_db", "ds_ns", "panel_power_db"))                # and no -3000 dB
    small = Job({**job.fields, "system": {"panel": {"num_rows": 2, "num_cols": 2}}})
    assert run_job(small, tmp_path / "small panel") == FINISHED
    assert json.loads((tmp_path / "small panel/metrics.json").read_text())[0]["panel_power_db"] is None
    answer = Trials(tmp_path / "trials").answer({"job": job.fields, "rays": 100_000, "links": [["A", 0]]})
    assert answer["ok"] and Run.open(answer["run"]).raw("A", 1).valid.sum() == 0


def test_a_launch_to_nobody(yard):
    from sionna.rt.sim.engine.stage import Stage
    stage = Stage.of_job(Job({**yard, "name": "empty", "points": [[5.0, 0.0, 1.5]]}))
    launcher = Launcher(stage.scene, Job({**yard, "name": "x"}).trace(1))
    nobody = launcher.trace([-8, 0, 4], [0, 0, 0], np.zeros((0, 3)))
    assert nobody.num_rx == 0 and nobody.meta["batches"] == [] and nobody.valid.shape == (0, 0)
    one = launcher.trace([-8, 0, 4], [0, 0, 0], [5.0, 0.0, 1.5], rx_velocities=[1.0, 0.0, 0.0])                       # vectors for one user
    assert one.num_rx == 1 and one.meta["rx_velocities"] == [[1.0, 0.0, 0.0]] and np.abs(one.doppler[one.valid]).max() > 5


def test_the_share_of_diffraction_is_one_of_the_job_alone(yard, tmp_path):
    """It is set for the launches of one run, and the next job in this process has the default again."""
    before = SBCandidateGenerator.DIFFRACTION_SAMPLING_PROBABILITY
    job = Job({**yard, "name": "edges", "points": [[5.0, 0.0, 1.5]], "diffraction_sampling_probability": 0.9})
    assert Trials(tmp_path).answer({"job": job.fields, "rays": 100_000, "links": [["A", 0]]})["ok"]
    assert SBCandidateGenerator.DIFFRACTION_SAMPLING_PROBABILITY == before == 0.2
    assert Launcher(None, job.trace(1), diffraction_share=0.9).solver._candidate_generator.DIFFRACTION_SAMPLING_PROBABILITY == 0.9


def test_a_run_says_that_it_solves_slowly(moving_job, tmp_path, monkeypatch):
    """Once, in the summary, where the user looks who wonders why the run takes ten times longer than estimated."""
    from sionna.rt.path_solvers import chain_evaluator
    monkeypatch.setattr(chain_evaluator, "constants_of_material", lambda _: None)
    job = Job({**moving_job.fields, "window": {"start_ms": 0, "stop_ms": 20}, "pass3": None, "progress_s": 0})
    assert run_job(job, tmp_path / "run") == FINISHED
    last = (tmp_path / "run/summary.log").read_text().splitlines()[-1]
    assert last.count("ten times longer") == 1 and "no warnings" not in last


def test_the_sectors_of_a_site_share_launches_and_get_the_paths_of_one_station(moving_job, tmp_path):
    """Main paths are traced without an antenna, so every sector must have those that a single station at its place has, from as many launches."""
    alone, site = Job({**moving_job.fields, "user_launches": 0}), Job({**moving_job.fields, "user_launches": 0, "stations": [{**moving_job.fields["stations"][0], "sectors": 3}]})
    for name, job in (("alone", alone), ("site", site)):
        assert run_job(job, tmp_path / name) == FINISHED
    one, three = Run.open(tmp_path / "alone"), Run.open(tmp_path / "site")
    assert [(s["name"], s["site"], s["sector"]) for s in three.stations.values()] == [("A-1", "A", 1), ("A-2", "A", 2), ("A-3", "A", 3)]
    assert three.info["launches"] == one.info["launches"]
    for t in (0, 40, 100):
        for number in (1, 3):
            wanted = one.store.paths_at(0, t, passes=(number,))
            for link in three.links:
                got = three.store.paths_at(link["id"], t, passes=(number,))
                assert np.array_equal(got["chain"], wanted["chain"]) and np.allclose(got["a"], wanted["a"], rtol=1e-4) and np.allclose(got["tau"], wanted["tau"])


@pytest.mark.parametrize("ghz", [0.7, 3.5, 28.0])
def test_a_scene_takes_carriers_beyond_the_stand_ins_of_its_file(tmp_path, ghz):
    """The exporter writes ITU materials in place of ours. That of a lawn has no data above 10 GHz, where ours has."""
    file = tmp_path / "scene.xml"
    ground = plate(tmp_path, "ground", [-9, -9, 0], [18, 0, 0], [0, 18, 0])
    floor = plate(tmp_path, "floor", [20, 0, 0], [5, 0, 0], [0, 5, 0])                          # of an opened building: it takes every wave
    file.write_text(f'''<scene version="2.1.0"><bsdf type="itu-radio-material" id="mat-placeholder-lawn_ground"><string name="type" value="medium_dry_ground"/>
        <float name="thickness" value="0.1"/></bsdf><shape type="ply" id="mesh-ground"><string name="filename" value="{ground}"/><ref id="mat-placeholder-lawn_ground" name="bsdf"/></shape>
        <bsdf type="itu-radio-material" id="mat-placeholder-floor_absorber"><string name="type" value="concrete"/><float name="thickness" value="0.1"/></bsdf>
        <shape type="ply" id="mesh-floor"><string name="filename" value="{floor}"/><ref id="mat-placeholder-floor_absorber" name="bsdf"/></shape></scene>''')
    scene, entry_of = load_scene({"version": "v1"}, frequency_hz=ghz * 1e9, xml=file)
    assert sorted(entry_of.values()) == ["floor_absorber", "lawn_ground"]
    name = next(name for name, entry in entry_of.items() if entry == "lawn_ground")
    _, eps, sigma, _ = entry_law(load_library(4), "lawn_ground", ghz)
    made = scene.objects[name].radio_material
    assert float(np.array(made.relative_permittivity)[0]) == pytest.approx(eps, rel=1e-5) and float(np.array(made.conductivity)[0]) == pytest.approx(sigma, rel=1e-5)


def test_stations_at_one_point_go_on_after_a_pause_and_take_what_users_launch(moving_job, tmp_path, monkeypatch):
    """With launches from the users as well: every station at the point holds the same paths, whether the run was paused or not. A run whose steps
    were counted otherwise, as before stations at one point shared launches, is refused rather than gone on with at the wrong step."""
    station = moving_job.fields["stations"][0]
    job = Job({**moving_job.fields, "checkpoint_s": 10, "stations": [{**station, "sectors": 3}, {**station, "name": "B", "azimuth_deg": 45.0}]})
    assert run_job(job, tmp_path / "whole") == FINISHED
    done = moving.MovingRun.proceed

    def pauses(self, step):
        if step.kind == "check" and step.at == 60:
            (self.out / "PAUSE").touch()
        return done(self, step)
    monkeypatch.setattr(moving.MovingRun, "proceed", pauses)
    assert run_job(job, tmp_path / "cut") == PAUSED
    shutil.copytree(tmp_path / "cut", tmp_path / "old")
    monkeypatch.setattr(moving.MovingRun, "proceed", done)
    assert run_job(job, tmp_path / "cut") == FINISHED
    whole, cut = Run.open(tmp_path / "whole"), Run.open(tmp_path / "cut")
    assert cut.info["sessions"] == 2 and whole.info["user_launches"] > 0 and not cut.missing()
    for t in (0, 40, 61, 100):
        for number in (1, 3):
            first = whole.store.paths_at(0, t, passes=(number,))
            for run in (whole, cut):
                for link in run.links:
                    got = run.store.paths_at(link["id"], t, passes=(number,))
                    assert np.array_equal(got["chain"], first["chain"]) and np.allclose(got["a"], first["a"], rtol=1e-4)
    monkeypatch.setattr(moving, "_at_one_point", lambda stations: {k: [k] for k in range(len(stations))})             # the plan of earlier versions
    with pytest.raises(SystemExit, match="an earlier version of the engine began"):
        run_job(job, tmp_path / "old")


def test_a_site_scene_with_changed_materials_runs_and_is_solved_again(moving_job, tmp_path, monkeypatch):
    """The scene of a site gets the library's materials and then the job's own over them. What the first left behind must not trouble the solver."""
    site, folder = tmp_path / "site", tmp_path / "site/modeling/s/v1/rt/simple"
    folder.mkdir(parents=True)
    (site / ".rtsite").write_text(json.dumps({"site": "s"}))
    (site / "modeling/s/v1/site.json").write_text(json.dumps({"wings": []}))
    (site / "channels/s").mkdir(parents=True)
    (site / "channels/s/links_v1.json").write_text(json.dumps({"base_stations": moving_job.fields["stations"], "probes": []}))
    floor, wall = plate(folder, "floor", [-30, -30, 0], [60, 0, 0], [0, 60, 0]), plate(folder, "wall", [-20, 8, 0], [40, 0, 0], [0, 0, 6])
    stand_in = lambda entry, kind: (f'<bsdf type="itu-radio-material" id="mat-placeholder-{entry}"><string name="type" value="{kind}"/><float name="thickness" value="0.1"/></bsdf>')
    shape = lambda name, file, entry: (f'<shape type="ply" id="mesh-{name}"><string name="filename" value="{file}"/><boolean name="face_normals" value="true"/>'
                                       f'<ref id="mat-placeholder-{entry}" name="bsdf"/></shape>')
    (folder / "s.xml").write_text("\n".join(['<scene version="2.1.0">', stand_in("lawn_ground", "medium_dry_ground"), stand_in("concrete_wall", "concrete"),
                                             shape("floor", floor, "lawn_ground"), shape("wall", wall, "concrete_wall"), "</scene>"]))
    monkeypatch.setenv("RT_SITE_ROOT", str(site))
    plain = {**moving_job.fields, "scene": {"version": "v1"}, "pass3": None, "foliage": None, "material_overrides": None}
    changed = {"concrete_wall": {"model": {"law": [40.0, 0, 5.0, 0]}}, "lawn_ground": {"scattering": {"S": 0.2, "pattern": "lambertian", "K_x": 0.2}}}
    power = {}
    for name, more in (("plain", {}), ("changed", {"material_overrides": changed})):
        job = Job({**{k: v for k, v in plain.items() if v is not None}, "name": name, **more}, site)
        assert job.mistakes() == [] and run_job(job, tmp_path / name) == FINISHED
        run = Run.open(tmp_path / name)
        stored = run.store.paths_at(0, 40, passes=(1,))
        solved = Resolver(run).solve("A", 1, stored["chain"], 40)
        order = np.argsort(solved["chain"]), np.argsort(stored["chain"])
        assert len(stored["chain"]) and np.allclose(solved["a"][order[0]], stored["a"][order[1]], rtol=2e-3, atol=1e-3 * np.abs(stored["a"]).max())
        power[name] = (np.abs(stored["a"]) ** 2).sum()
    assert power["changed"] > 1.02 * power["plain"]                                    # the wall reflects more
