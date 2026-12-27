"""The job file: production jobs pass, every kind of mistake is named before anything runs, stations and users are resolved."""
import json
import math
import re

import pytest

from sionna.rt.sim.data import fields
from sionna.rt.sim.data.estimate import estimate
from sionna.rt.sim.data.jobspec import Job, JobError
from sionna.rt.sim.data.site import engine_suffices

SCENE = {"version": "v1", "detail": "simple", "clutter": True, "rt_dir": "rt"}
STILL = Job.new_still("a_run", "channels/x/links.json", SCENE).fields
MOVING = Job.new_moving("a_run", "w", 0, 1000, SCENE).fields
DARK = {"los": False, "specular_reflection": False, "diffraction": False}
wrong = lambda job, **change: Job({**job, **change}).mistakes(files=False)


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A site with two stations, three users and one building."""
    monkeypatch.setenv("RT_SITE_ROOT", str(tmp_path))
    (tmp_path / ".rtsite").write_text('{"site": "x", "scene": {"version": "v1"}}')
    folder = tmp_path / "modeling/x/v1"
    (folder / "rt/simple").mkdir(parents=True)
    (folder / "rt/simple/x.xml").write_text('<scene><bsdf id="placeholder-brick_wall"/><bsdf id="placeholder-tree_wood"/></scene>')
    (folder / "site.json").write_text(json.dumps({"wings": [["hall", "brick", [[10, 20, 10, 20, 12.0]]]]}))
    stations = [{"name": n, "position": [x, 0, 10], "orientation": [0.1, 0.2, 0]} for n, x in (("A", 0), ("B", 50))]
    probes = [{"id": 2 * u + s, "ue": u, "ue_seed": u, "station": "AB"[s], "position": [5.0 * u, 3, 1.5], "los": True, "d2d_m": 1.0, "d3d_m": 2.0} for u in range(3) for s in (0, 1)]
    (tmp_path / "channels/x").mkdir(parents=True)
    (tmp_path / "channels/x/links_v1.json").write_text(json.dumps({"base_stations": stations, "links": probes, "probes": probes}))
    return tmp_path


still = lambda **change: Job({**STILL, "probes": "channels/x/links_v1.json", **change})


def test_a_field_that_is_left_out_has_the_default_of_the_table():
    bare = Job({"name": "x", "scene": {"version": "v1"}, "probes": "a", "pass1": {"seed": 3}, "pass2": {"seed": 4}})
    assert bare.trace(1).max_depth == fields.default("pass1.max_depth") == 6 and bare.trace(2).specular_suffixes and not bare.trace(1).specular_suffixes
    assert bare["library_version"] == fields.default("library_version") and bare["sionna_rt"] == fields.default("sionna_rt") and bare.trace(3) is None
    assert bare["diffraction_sampling_probability"] == 0.5
    assert bare.same_as(Job({**bare.fields, "pass1": {**fields.defaults("pass1"), "seed": 3}}))
    assert "specular_suffixes" not in STILL["pass1"] and wrong(STILL, pass1={**STILL["pass1"], "specular_suffixes": True})


def test_names_that_are_gone_are_unknown_fields():
    for gone in ({"bs": ["A"]}, {"traj": [1]}, {"max_probes_per_bs": 2}, {"guard": {"batch": 4, "table_size": 200_000_000}}):
        assert any("A job has no field" in b for b in wrong(STILL, **gone)), gone


# ------------------------------------------------------------------------------------------------ the engine
@pytest.mark.parametrize("oldest, engine, runs", [
    (None, "2.2.1", True), ("2.2.1+weber.3", "2.2.1+weber.3", True), ("2.2.1+weber.3", "2.2.1+weber.10", True), ("2.2.1", "2.2.1+weber.3", True),
    ("2.2.1+weber.4", "2.2.1+weber.3", False), ("2.2.1+weber.3", "2.2.1", False), ("2.2.1+weber.3", "2.3.0+weber.4", False), ("newest", "2.2.1+weber.3", False)])
def test_a_job_names_the_oldest_engine_that_may_run_it(oldest, engine, runs):
    assert engine_suffices(oldest, engine) == runs


def test_check_names_an_engine_that_is_too_old(site):
    assert not still().mistakes()
    assert [b for b in still(sionna_rt="2.2.1+weber.99").mistakes() if "2.2.1+weber.99" in b] and not still(sionna_rt="2.2.1+weber.99").mistakes(files=False)


# ------------------------------------------------------------------------------------------------ the table
def test_the_table_is_complete_and_consistent():
    keys = {"path", "label", "words", "kind", "for", "default", "unit", "min", "max", "good", "risky_below", "risky_above", "choices", "expert", "what", "risk"}
    assert len(fields.BY_PATH) == len(fields.FIELDS)
    for f in fields.FIELDS:
        assert set(f) == keys and f["what"] and f["kind"] in ("number", "integer", "bool", "choice", "text", "list", "object") and f["for"] in ("static", "tracked", "both"), f["path"]
        assert fields._refused(f, f["default"]) is None, f["path"]
        assert (bool(f["choices"]) == (f["kind"] == "choice") or f["kind"] == "list") and len(f["words"] or []) in (0, len(f["choices"] or [])) and (f["risk"] or f["risky_below"] is f["risky_above"] is None), f["path"]
        for k in ("good", "risky_below", "risky_above"):
            for v in [f[k]] if not isinstance(f[k], list) else f[k]:
                assert v is None or f["kind"] == "bool" or fields._refused(f, v) is None, f["path"]
    json.dumps(fields.FIELDS, allow_nan=False)
    names = [f["label"] for f in fields.FIELDS]
    assert len(set(names)) == len(names) and not [n for n in names if "_" in n or not n[0].isupper()]


def test_new_jobs_are_sound_and_carry_the_defaults():
    for job in (STILL, MOVING):
        j = Job(job)
        assert j.mistakes(files=False) == [] and j.risks() == []
        assert all(j[f["path"]] == f["default"] for f in fields.FIELDS if f["for"] in ("both", j.scope) and "." not in f["path"] and f["path"] not in ("name", "probes", "site"))
    assert not Job(STILL).moving and Job(MOVING).moving and Job(MOVING).trace(3) is None
    assert Job(MOVING).trace(1).samples_per_src == 256_000_000 and Job(STILL).system()["panel"].num_ports == 64


# ------------------------------------------------------------------------------------------------ mistakes
@pytest.mark.parametrize("job, change, says", [
    (MOVING, {"vary_sed": True}, "A job has no field vary_sed; did you mean vary_seed? [vary_sed]"),
    (MOVING, {"probes": "x"}, "A job has no field probes; `sim fields --all` lists them. [probes]"),
    (STILL, {"solve_ms": 1}, "A job has no field solve_ms;"),
    (MOVING, {"window": {"start_ms": 50, "stop_ms": 900}}, "The start of the simulated time (0.05 s) must be a multiple of the 100 ms between previews: start at 0 s or 0.1 s. [window.start_ms, preview_ms]"),
    (MOVING, {"window": {"start_ms": 0}}, "Simulated time: give its start and its end, the end after the start. [window.start_ms, window.stop_ms]"),
    (MOVING, {"window": {"start_ms": 0, "stop_ms": 995}}, "The simulated time (0.995 s) must be a multiple of the 10 ms between launches: take 5 ms, or 1.0 s. [discovery_ms, window.stop_ms]"),
    (MOVING, {"diffuse_discovery_ms": 15}, "Time between launches for diffuse paths: 15 ms is not a multiple of the 10 ms between launches. Take 10 or 20 ms. [diffuse_discovery_ms, discovery_ms]"),
    (MOVING, {"blockage": "soft"}, 'People and cars in the way: "soft" is not one of the choices. Take "cut" (block the path at once) or "knife_edge" (weaken it gradually). [blockage]'),
    (MOVING, {"launch_max": 0}, "Launches at one time, at most: 0 is too small. Enter a value from 1 to 16. [launch_max]"),
    (MOVING, {"launch_max": 3, "vary_seed": False}, "switch on “New rays at every launch”, or launch once at a time. [launch_max, vary_seed]"),
    (MOVING, {"solve_ms": 3}, "The time step (3 ms) must divide the 10 ms between launches: take 2.5 or 5 ms. [solve_ms, discovery_ms]"),
    (MOVING, {"solve_ms": 0.01}, "Time step: 0.01 ms is too small. Enter a value of 0.05 ms or more. [solve_ms]"),
    (MOVING, {"discovery_ms": 2.5}, "Time between launches: 2.5 is not a whole number. Enter one of 1 ms or more. [discovery_ms]"),
    (MOVING, {"world": {"kind": "generated", "idd": "w"}}, "did you mean id"),
    (MOVING, {"foliage": {"season": "bare"}}, 'Tree crowns: their model is missing. Write "crowns"'),
    (MOVING, {"foliage": {"model": "leaves"}}, 'Tree crowns: "leaves" is not one of the choices. Take "crowns" (weaken the paths that cross them). [foliage.model]'),
    (STILL, {"probes": None}, "Say where the users stand: take them from a file, or place at least one by hand. [probes, points]"),
    (STILL, {"points": [[0, 0, 1.5]]}, "keep one of the two. [probes, points]"),
    (STILL, {"probes": None, "points": [[0, 0]]}, "Users placed by hand: give at least one, each with its position [x, y, z] in metres, or inside a building as {\"building\": its name, \"floor\": 1 for the ground floor, \"at\": [x, y]}. [points]"),
    (STILL, {"part": [3, 2]}, "with k from 0 to n - 1. [part]"),
    (STILL, {"system": {"panel": {"polarisation": "V"}}}, "did you mean polarization"),
    (STILL, {"system": {"num_prb": 5000}}, "Resource blocks: 5000 is too large. Enter a value from 1 to 275. [system.num_prb]"),
    (STILL, {"system": {"scs_hz": 20e3}}, "Take 15000 (15 kHz), 30000 (30 kHz), 60000 (60 kHz) or 120000 (120 kHz). [system.scs_hz]"),
    (STILL, {"system": {"carrier_hz": 3.5}}, "Carrier: 3.5 Hz is too small. Enter a value from 0.1 GHz to 100 GHz. [system.carrier_hz]"),
    (STILL, {"pass1": {"max_dept": 6}}, "did you mean max_depth"),
    (STILL, {"pass1": {"los": 1}}, "Line of sight: 1 is neither on nor off. Write true or false. [pass1.los]"),
    (STILL, {"guard": 8}, "write it as an object, {...}. [guard]"),
    (STILL, {"name": "a/b"}, "Give the run a name of letters, digits, - and _ only: it names the project folder. [name]"),
    (STILL, {"pass1": None, "pass2": None}, "Every way for waves to travel is off. Switch on line of sight, specular reflection, diffraction or diffuse scattering. [pass1, pass2]"),
    (STILL, {"pass1": {**STILL["pass1"], **DARK}, "pass2": None}, "Every way for waves to travel is off."),
    (STILL, {"pass1": None, "pass2": None, "pass3": {"transmit_entries": ["glass_shelter"]}}, "diffuse scattering, which transmission through glass only adds to. [pass1, pass2]"),
    (STILL, {"pass1": {**STILL["pass1"], **DARK}}, "the launches for main paths find nothing: switch it on, or leave these launches out (null). [pass1]"),
    (STILL, {"pass2": {**STILL["pass2"], "diffuse_reflection": False}}, "Diffuse scattering is off, so the launches for diffuse paths find nothing"),
    (STILL, {"material_overrides": ["brick_wall"]}, "Changed materials: [\"brick_wall\"] is not an object, written {...}. [material_overrides]"),
    (STILL, {"pass3": {"refraction": True}}, 'Transmission through glass: choose at least one kind of pane, "glass_shelter" (panes of bus shelters), "vehicle_glass" (windows of vehicles) or "vehicle_film_glass" (windows of vehicles with a film against the sun), or switch it off.'),
])
def test_mistakes_are_named(job, change, says):
    assert any(says in p for p in wrong(job, **change)), wrong(job, **change)


def cases_of(test) -> list:
    return next(mark.args[1] for mark in test.pytestmark if mark.name == "parametrize")


def test_a_message_is_for_the_page_and_for_the_file(site):
    """A sentence in plain words with what to do, then the fields it is about in square brackets. The sentence names no field, except where
    somebody wrote one that does not exist, or left out one of a station."""
    said = [m for job, change, _ in cases_of(test_mistakes_are_named) for m in wrong(job, **change)] + [m for change, _ in cases_of(test_what_the_site_lacks_is_named) for m in still(**change).mistakes()]
    said += [m for change in ({"discovery_ms": 50, "pass1": {**MOVING["pass1"], "max_depth": 2, **DARK, "los": True}}, {"vary_seed": False}) for m in Job({**MOVING, **change}).fitted().risks()]
    known = {p.rsplit(".", k)[0] for p in fields.BY_PATH for k in range(p.count(".") + 1)}
    technical = re.compile("|".join(re.escape(p) for p in sorted(known, key=len, reverse=True) if "_" in p or "." in p))
    assert len(said) > 55
    for m in said:
        text, about = re.fullmatch(r"(.+[.?]) \[([\w.]+(?:, [\w.]+)*)\]", m).groups()
        if "has no field" not in text:
            assert set(about.split(", ")) <= known and not technical.search(text), m


@pytest.mark.parametrize("launch, start, stop, says", [
    (7, 0, 1000, "The simulated time (1.0 s) must be a multiple of the 7 ms between launches: take 5 or 10 ms, or 1.001 s."),
    (30, 0, 1000, "take 20 ms, or 0.99 s."), (10, 0, 1003, "between launches: take 1.0 s."), (7, 1000, 2001, "(1.0 s) must be a multiple of the 7 ms between launches: start at 0.945 s or 1.05 s."),
    (10, 137, 1137, "(0.137 s) must be a multiple of the 10 ms between launches: start at 0.1 s or 0.2 s."), (10, 130, 1130, "of the 100 ms between previews: start at 0.1 s or 0.2 s."),
    (7, 0, 1001, None), (8, 1000, 2000, None), (20, 0, 8000, None)])
def test_the_simulated_time_is_cut_into_launches(launch, start, stop, says):
    """As the page asks: with the other times fitted to the one between launches."""
    job = Job({**MOVING, "discovery_ms": launch, "window": {"start_ms": start, "stop_ms": stop}, "solve_ms": 0.5}).fitted()
    bad = job.mistakes(files=False)
    assert bad == [] if says is None else len(bad) == 1 and says in bad[0], bad
    assert job["diffuse_discovery_ms"] <= 40 and job["preview_ms"] <= 200 and job["preview_ms"] % job["diffuse_discovery_ms"] == job["block_ms"] % launch == job["lookahead_ms"] % launch == 0


@pytest.mark.parametrize("ms, fine", [(1, True), (0.5, True), (0.125, True), (2, True), (10, True), (3, False), (0.3, False), (20, False)])
def test_a_step_divides_the_time_between_launches(ms, fine):
    assert (wrong(MOVING, solve_ms=ms) == []) is fine


def test_risks_and_fitting():
    fast = Job({**MOVING, "discovery_ms": 40})
    assert fast.mistakes(files=False) and fast.fitted().mistakes(files=False) == [] and Job(MOVING).fitted().fields == MOVING
    assert fast.fitted().risks() == ["Time between launches: 40 ms. Paths that are strong for a moment, mostly off moving bodies, are missed or found late. Recommended: 5 to 10 ms. [discovery_ms]"]
    assert "New rays at every launch: off." in Job({**MOVING, "vary_seed": False}).risks()[0]
    assert "Rays per launch: 10 million rays. Fewer rays miss much more power and save little time. Recommended: 256 million rays. [pass1.samples_per_src]" in Job({**STILL, "pass1": {**STILL["pass1"], "samples_per_src": 10 ** 7}}).risks()
    without = {**STILL, "pass1": {**STILL["pass1"], "specular_reflection": False}, "pass2": {**STILL["pass2"], "specular_reflection": False, "specular_suffixes": False}}
    off, many = Job(without).risks()                                                                    # nothing about suffixes over mirrors: nobody expects any
    assert off == "Specular reflection: off. All reflected paths are missing. [pass1.specular_reflection]" and "over ten times as many" in many
    assert many.endswith("Take 1 million rays per launch for them. [pass2.samples_per_src, pass2.specular_reflection]")
    fewer = Job({**without, "pass2": {**without["pass2"], "samples_per_src": 1_000_000}}).risks()
    assert len(fewer) == 2 and fewer[1].endswith("than estimated. [pass2.samples_per_src, pass2.specular_reflection]") and len(Job({**without, "pass2": None}).risks()) == 1
    assert any("Mirrors after the last scattering: off." in r for r in Job({**STILL, "pass2": {**STILL["pass2"], "specular_suffixes": False}}).risks())


def test_a_test_world_describes_itself():
    assert wrong(MOVING, world={"kind": "tracks", "tracks": [{"ue": 0, "start": [0, 0, 1], "end": [9, 0, 1], "speed": 1}]}) == []


# ------------------------------------------------------------------------------------------------ the site
def test_stations_and_users_are_resolved(site):
    job = still()
    assert job.mistakes() == [] and [s["name"] for s in job.stations()] == ["A", "B"] and job.stations()[0]["orientation"] == [0.1, 0.2, 0.0]
    links = job.links()
    assert [l["id"] for l in links] == list(range(6)) and [(l["station"], l["ue"]) for l in links[:3]] == [("A", 0), ("B", 0), ("A", 1)] and links[0]["d2d_m"] == 1.0
    assert links[2]["ue_orientation"] == links[3]["ue_orientation"] != links[0]["ue_orientation"]
    assert [l["ue"] for l in still(part=[1, 2]).links()] == [1, 1] and len(still(max_users=2, stations=["B"]).links()) == 2


def test_moved_and_new_stations(site):
    job = still(stations=[{"name": "A", "position": [0, -5, 8]}, {"name": "C", "position": [30, 0, 6], "azimuth_deg": 90, "downtilt_deg": 5}])
    a, c = job.stations()
    assert a["position"] == [0, -5, 8] and a["orientation"] == [0.1, 0.2, 0.0] and c["orientation"] == pytest.approx([math.pi / 2, math.radians(5), 0])
    links = job.links()
    assert job.mistakes() == [] and len(links) == 6 and len({l["id"] for l in links}) == 6 and all(l["los"] is None for l in links)
    assert links[0]["d2d_m"] == pytest.approx(8) and {l["ue"] for l in links if l["station"] == "C"} == {0, 1, 2}


@pytest.mark.parametrize("change, says", [
    ({"stations": ["Q"]}, "Station Q is not one of the site's (A, B). Take one of them, or give the new one with its position, azimuth_deg and downtilt_deg. [stations]"),
    ({"stations": [{"name": "Q", "position": [0, 0, 5]}]}, "Station Q is not one of the site's. A new one needs azimuth_deg and downtilt_deg as well. [stations]"),
    ({"stations": [{"name": "A", "position": [15, 15, 5]}]}, "Station A at 15, 15, 5 m stands inside the building hall: move it, or raise it above 12 m. [stations]"),
    ({"stations": ["A", "A"]}, "The stations A and A have the same name: give one of them another. [stations]"),
    ({"probes": None, "points": [[0, 0, 1.5], [12, 12, 1.5]]}, "User 1 placed by hand at 12, 12, 1.5 m stands inside the building hall: move it, or raise it above 12 m. To let waves into buildings, say how their walls are, as in \"buildings\": {\"high_loss_share\": 0.5}. [points]"),
    ({"probes": None, "points": [[0, 0, 1.5], [3, 3, -0.5]]}, "User 1 placed by hand at 3, 3, -0.5 m lies below the ground, which is at 0 m: raise it. [points]"),
    ({"stations": [{"name": "A", "position": [15, 15, -5]}]}, "Station A at 15, 15, -5 m lies below the ground"),
    ({"probes": "nowhere.json"}, "Users file does not exist at this site. Choose another, or make it first ("),
    ({"scene": {"version": "v9"}}, "The scene v9 does not exist at this site"),
    ({"scene": {"version": "v1", "file": "munich"}}, "Two scenes are named, a version of the site's and a file: keep one of the two. [scene.version, scene.file]"),
    ({"pass3": {"transmit_entries": ["shelter_glass"]}}, "transmit entry shelter_glass is not in the material library"),
    ({"pass3": {"transmit_entries": ["brick_wall"]}}, "only thin uniform sheets"),
    ({"material_overrides": {"brick_wal": {"thickness_m": 0.2}}}, "Changed materials: the library has no brick_wal. Take "),
    ({"material_overrides": {"brick_wall": {"scattering_coefficient": 0.4}}}, "Changed materials: brick_wall has no property scattering_coefficient. Take "),
    ({"foliage": {"model": "crowns"}}, "has no crowns ("),
])
def test_what_the_site_lacks_is_named(site, change, says):
    assert any(says in m for m in still(**change).mistakes()), still(**change).mistakes()


def test_a_carrier_beyond_what_is_known_is_warned_about_and_not_refused(site):
    far = still(system={"carrier_hz": 60e9}, library_version=3)
    assert far.mistakes() == []
    said, = [r for r in far.risks() if r.startswith("Carrier")]
    assert "have no data for 60 GHz and keep those of the nearest frequency" in said and "tree_wood: as at 3.6 GHz" in said and said.endswith("[system.carrier_hz]")
    assert not [r for r in still(library_version=3).risks() if r.startswith(("Carrier", "Tree crowns"))]
    (site / "modeling/x/v1/rt/crowns.json").write_text('{"trees": [{"crown": {"center": [0, 0, 5], "radii": [2, 2, 3]}}]}')
    warned = lambda ghz, **more: [r for r in still(foliage={"model": "crowns", **more}, system={"carrier_hz": ghz * 1e9}).risks() if r.startswith("Tree crowns")]
    assert not warned(28) and not warned(60, db_per_m=3) and "from 0.8 to 28 GHz" in warned(60)[0] and "from 0.8 to 7 GHz" in warned(28, season="bare")[0]


def test_the_library_has_its_bands_and_says_what_is_rough(site):
    """Every scene material has a value of its own at every band; above 10 GHz the job says what is estimated."""
    from sionna.rt.sim.propagation import materials as m
    lib, known = m.load_library(4), m.evidence(4)
    assert [b["id"] for b in known["bands"]] == ["2.6", "3.5", "4.9", "7", "15", "28"]
    assert set(known["entries"]) == {k for k, e in lib["entries"].items() if not e.get("absorber")}
    for band in known["bands"]:
        ghz = band["carrier_hz"] / 1e9
        assert all(m.known_at(lib, k, ghz) == ghz for k in lib["entries"])
        assert all({"kind", "source", "scattering"} <= set(rows[band["id"]]) and {rows[band["id"]]["source"], rows[band["id"]]["scattering"]["source"]} <= set(known["sources"]) for rows in known["entries"].values())
        said = [r for r in still(system={"carrier_hz": band["carrier_hz"]}).risks() if r.startswith("Carrier")]
        assert len(said) == (ghz > 10) and all("estimates" in r or "assumed" in r for r in said)


def test_sheets_of_glass_may_transmit(site):
    assert still(pass3={"transmit_entries": ["glass_shelter", "vehicle_glass"]}).mistakes() == []


def test_a_job_with_a_site_of_its_own_needs_no_current_one(site, tmp_path_factory, monkeypatch):
    """Job(fields, root) and Job.load(file, root) name the site folder, wherever the process runs."""
    from sionna.rt.sim.world import scene
    monkeypatch.delenv("RT_SITE_ROOT")
    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    (site / "modeling/x/v1/rt/crowns.json").write_text(json.dumps({"trees": [{"crown": {"center": [0, 0, 5], "radii": [1, 1, 1]}}]}))
    job = Job({**STILL, "site": "x", "probes": "channels/x/links_v1.json", "foliage": {"model": "crowns"}}, site)
    assert job.mistakes() == []
    monkeypatch.setattr(scene, "load_scene", lambda spec, **where: scene.scene_file(spec, where["site"], where["root"]))
    assert scene.load_scene_of(job) == site / "modeling/x/v1/rt/simple/x.xml"


def test_a_station_on_a_roof_is_fine(site):
    assert still(stations=[{"name": "A", "position": [15, 15, 14]}]).mistakes() == []


def test_a_scene_of_sionna_needs_no_site(tmp_path, monkeypatch):
    monkeypatch.delenv("RT_SITE_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    one = {"name": "S", "position": [0, 0, 20], "azimuth_deg": 0, "downtilt_deg": 10}
    job = Job.new_still("first", [[10, 0, 1.5]], {"file": "simple_street_canyon"}, stations=[one])
    assert job.mistakes() == [] and job.trace(2) is None and job["site"] == "simple_street_canyon" and job.scene_xml().exists() and len(job.links()) == 1
    deep = Job.new_still("first", [[10, 0, -0.01], [10, 0, -5]], {"file": "simple_street_canyon"}, stations=[{**one, "position": [0, 0, -5]}]).mistakes()
    assert len(deep) == 2 and "Station S at 0, 0, -5 m lies below the ground" in deep[0] and "User 1 placed by hand" in deep[1]              # its ground is 3 cm thick
    walk = {"ue": 0, "start": [10, 0, 1], "end": [20, 0, -2], "speed": 1}
    low, = Job.new_moving("w", {"kind": "tracks", "tracks": [walk]}, 0, 100, {"file": "simple_street_canyon"}, stations=[one]).mistakes()
    assert "The end of track 0 at 20, 0, -2 m lies below the ground" in low
    assert "Stations: this scene has none of its own. Add at least one, with its place, azimuth and downtilt. [stations]" == Job.new_still("first", [[10, 0, 1.5]], {"file": "munich"}).mistakes()[0]
    assert "neither a file nor a scene of Sionna" in Job.new_still("first", [[10, 0, 1.5]], {"file": "atlantis"}, stations=[one]).mistakes()[0]
    assert any("finds nothing" in r for r in Job.new_still("first", [[10, 0, 1.5]], {"file": "munich"}, stations=[one], pass2=STILL["pass2"]).risks())


def test_saving_and_loading(site):
    path = still().save()
    assert path == site / "jobs/static/a_run.json" and Job.load(path).fields == still().fields
    with pytest.raises(JobError, match="exists"):
        still(note="another").save()
    assert Job.load(path)["note"] == "" and Job.load(still(note="another").save(overwrite=True))["note"] == "another"
    path.write_text('{"name": "x", "world": {}}')
    with pytest.raises(JobError, match="cannot run"):
        Job.load(path)
    with pytest.raises(JobError, match="cannot read"):
        Job.load(site / "nothing.json")


# ------------------------------------------------------------------------------------------------ the estimate
def test_the_estimate_follows_what_a_run_does():
    seconds = lambda users=8, stations=4, **change: estimate(Job({**MOVING, **change}), users, stations)["parts"]
    a, b = seconds(), seconds(solve_ms=0.5)
    assert b["solving them"] == pytest.approx(2 * a["solving them"], rel=0.01) and b["finding paths"] == a["finding paths"]
    assert seconds(discovery_ms=5)["finding paths"] == pytest.approx(2 * a["finding paths"], rel=0.01)
    assert seconds(users=16)["finding paths"] == pytest.approx(2 * a["finding paths"]) and seconds(users=4)["finding paths"] < a["finding paths"]
    glass = seconds(pass3={**STILL["pass1"], "refraction": True})
    assert 1.5 < glass["finding paths"] / a["finding paths"] < 2 and a["solving them"] < glass["solving them"] < 1.2 * a["solving them"]
    assert "diffuse paths" not in seconds(pass2=None)
    dark = seconds(pass1={**MOVING["pass1"], "diffraction": False})
    assert dark["finding paths"] == pytest.approx(0.58 * a["finding paths"]) and dark["solving them"] == a["solving them"] and dark["diffuse paths"] == a["diffuse paths"]
    assert seconds(pass2=PLAIN)["diffuse paths"] < 0.7 * a["diffuse paths"]                          # new jobs keep all suffixes


def test_an_instant_takes_longer_while_more_chains_come_into_use():
    """Their number grows until keep_ms has passed, and then stays."""
    per_instant = lambda ms, **change: estimate(Job({**MOVING, **change, "window": {"start_ms": 0, "stop_ms": ms}}), 8, 4)["parts"]["solving them"] / (ms + 1)
    assert 1.2 * per_instant(200) < per_instant(1000) < 1.3 * per_instant(8000) and per_instant(8000) == pytest.approx(per_instant(16000), rel=0.05)
    assert per_instant(8000, keep_ms=500) < 0.85 * per_instant(8000)


PLAIN = {**MOVING["pass2"], "specular_suffixes": False}
# window (ms), users, stations, changes: seconds of finding, solving and diffuse paths; bytes; seconds of all with the check
RUNS = [((2800, 3000), 4, 3, {"pass2": PLAIN}, (59.0, 12.6, 20.7), 46.9e6, 98.7 + 15.5),
        ((2800, 3200), 8, 4, {"pass2": PLAIN}, (208.0, 63.1, 111.6), 161.4e6, 400.5 + 25.3),
        ((2800, 4000), 4, 3, {"launch_max": 4, "pass2": None}, (535.8, 112.8, None), 106.1e6, None)]


@pytest.mark.parametrize("window, users, stations, change, seconds, size, total", RUNS)
def test_the_estimate_fits_the_runs_it_was_made_from(window, users, stations, change, seconds, size, total):
    job = Job({**MOVING, "user_launches": 0, "block_ms": 100, "window": dict(zip(("start_ms", "stop_ms"), window)), **change})
    e = estimate(job, users, stations)
    for what, measured in zip(("finding paths", "solving them", "diffuse paths"), seconds):
        assert measured is None or e["parts"][what] == pytest.approx(measured, rel=0.2 if what == "solving them" else 0.1), what
    assert e["bytes"] == pytest.approx(size, rel=0.15) and (total is None or e["seconds"] == pytest.approx(total, rel=0.1))


def test_the_estimate_of_a_long_run_fits_its_size():
    assert estimate(Job({**MOVING, "user_launches": 0, "window": {"start_ms": 0, "stop_ms": 8000}}), 8, 4)["bytes"] == pytest.approx(1.716e9, rel=0.1)


def test_the_estimate_counts_the_launches_from_users_and_what_they_find():
    """100 ms with 16 users and 4 stations: a fifth more launching time and 1.44 times the paths on the disk; several cards share it."""
    job = lambda n: Job({**MOVING, "user_launches": n, "pass2": None, "window": {"start_ms": 0, "stop_ms": 100}})
    off, on = (estimate(job(n), 16, 4) for n in (0, 2))
    assert off["parts"]["paths from the users' end"] == 0 and 0.1 < on["parts"]["paths from the users' end"] / on["parts"]["finding paths"] < 0.35
    assert 1.2 < on["bytes"] / off["bytes"] < 1.5
    two = estimate(job(2), 16, 4, cards=2)
    assert two["parts"]["finding paths"] == on["parts"]["finding paths"] / 2 and two["parts"]["starting and checking"] == on["parts"]["starting and checking"] and "2 RTX" in two["on"]


@pytest.mark.parametrize("names, says", [
    (["A.1", "A.2"], None), (["roof-1", "roof_1"], None), (["A", "a"], "The stations A and a have the same name, but for upper and lower case: give one of them another."), (["A/B", "C"], "Station A/B: files are named after it"),
    (["..", "C"], "Station ..: files"), (["A.", "C"], "Station A.: files"), (["Nul", "C"], "Station Nul: files"), (["", "C"], "Station : files"), (["A", "A"], "The stations A and A have the same name: give one of them another.")])
def test_station_names_are_names_of_files(names, says):
    placed = [{"name": n, "position": [k, 0, 10], "azimuth_deg": 0, "downtilt_deg": 0} for k, n in enumerate(names)]
    bad = Job.new_still("first", [[10, 0, 1.5]], {"file": "munich"}, stations=placed).mistakes()
    assert (not bad) if says is None else any(says in b for b in bad), bad


def test_settings_that_the_solver_refuses_together():
    assert any("“Mirrors after the last scattering” and transmission in the diffuse paths cannot go together" in b for b in wrong(STILL, pass2={**STILL["pass2"], "refraction": True}))
    assert not wrong(STILL, pass2={**STILL["pass2"], "refraction": True, "specular_suffixes": False}) and not wrong(MOVING, diffraction_sampling_probability=0.5)
    assert wrong(STILL, name="con") and wrong(STILL, name="a.b")


# ------------------------------------------------------------------------------------------------ the same job
def test_jobs_are_the_same_when_all_that_decides_the_result_agrees():
    job = Job(STILL)
    assert job.same_as(Job({**STILL, "note": "again", "checkpoint_s": 60, "progress_s": 60, "server_alias": "x"}))
    assert job.same_as(Job({**STILL, "guard": {}}))                              # what is left out has its default
    assert job.same_as(Job({**STILL, "material_overrides": None}))
    for field, change in {"pass1.seed": {"pass1": {**STILL["pass1"], "seed": 8}}, "pass2": {"pass2": None}, "name": {"name": "another"},
                          "probes": {"probes": "others.json"}, "material_overrides": {"material_overrides": {"brick_wall": {"scattering": {"S": 0.1}}}}}.items():
        assert job.differences(Job({**STILL, **change})) == [field] and not job.same_as(Job({**STILL, **change}))
    moving = Job(MOVING)
    assert moving.differences(Job({**MOVING, "window": {"start_ms": 0, "stop_ms": 200}})) == ["window.stop_ms"] and "world.id" in moving.differences(Job({**MOVING, "world": {**MOVING["world"], "id": "v"}}))


# ------------------------------------------------------------------------------------------------ sites with sectors
def test_sectors_share_the_launches_for_main_paths():
    site = {"name": "M", "position": [1, 2, 25], "azimuth_deg": 0, "downtilt_deg": 12}
    one, three = (Job({**MOVING, "stations": [{**site, "sectors": n}]}) for n in (1, 3))
    once, thrice = estimate(one, 4, 1)["parts"], estimate(three, 4, 3)["parts"]
    assert estimate(three, 4, 1)["parts"]["finding paths"] == pytest.approx(once["finding paths"])                    # told another number of stations
    assert thrice["finding paths"] == pytest.approx(once["finding paths"]) and thrice["diffuse paths"] == pytest.approx(3 * once["diffuse paths"], rel=0.02)


def test_a_site_with_sectors_stands_for_a_station_each():
    job = Job({"scene": {"file": "munich"}, "points": [[0, 0, 1.5], [9, 0, 1.5]], "stations": [{"name": "M", "position": [1, 2, 25], "azimuth_deg": 150, "downtilt_deg": 12, "sectors": 3},
                                                                                             {"name": "T", "position": [50, 0, 10], "azimuth_deg": 0, "downtilt_deg": 5}]})
    m1, m2, m3, t = job.stations()
    assert [s["name"] for s in (m1, m2, m3, t)] == ["M-1", "M-2", "M-3", "T"] and [(s["site"], s["sector"]) for s in (m1, m2, m3)] == [("M", 1), ("M", 2), ("M", 3)]
    assert [round(s["azimuth_deg"]) % 360 for s in (m1, m2, m3)] == [150, 270, 30] and {tuple(s["position"]) for s in (m1, m2, m3)} == {(1, 2, 25)}
    assert all(s["orientation"][1:] == m1["orientation"][1:] and "sectors" not in s for s in (m1, m2, m3)) and "site" not in t
    links = job.links()
    assert len(links) == 8 and len({l["id"] for l in links}) == 8 and [l["station"] for l in links[:4]] == ["M-1", "M-2", "M-3", "T"]


@pytest.mark.parametrize("sectors", [2, 0, "3", True, 3.5, 3.0])
def test_other_numbers_of_sectors_are_refused(sectors):
    job = Job.new_still("a_run", [[0, 0, 1.5]], {"file": "munich"}, stations=[{"name": "M", "position": [1, 2, 25], "azimuth_deg": 0, "downtilt_deg": 12, "sectors": sectors}])
    assert any("sectors must be 1 or 3" in str(m) for m in job.mistakes())


def test_names_of_sites_and_misspelt_fields_of_stations(site):
    macro = {"name": "M", "position": [1, 2, 25], "azimuth_deg": 0, "downtilt_deg": 12}
    said = lambda *stations: still(probes=None, points=[[0, 0, 1.5]], stations=list(stations)).mistakes()
    assert said({**macro, "sectors": 3}) == [] and said({**macro, "sectors": None}) == []
    assert "The stations M and M have the same name" in said({**macro, "sectors": 3}, macro)[0]
    assert "Station M has no field sector." in said({**macro, "sector": 3})[0]
    assert estimate(Job({**MOVING, "stations": [{**macro, "sectors": None}]}), 4, 1)["seconds"] > 0


@pytest.mark.parametrize("change", [{"lawn_ground": {"model": {"table": {"low": [4, 0.01]}}}}, {"brick_wall": {"model": {"law": [1, 2]}}}, {"brick_wall": {"model": {"itu": "cheese"}}},
                                    {"brick_wall": {"scattering_at": {"28": 0.3}}}, {"brick_wall": {"scattering": {"S": 1.2}}}, {"brick_wall": {"model": {"law": [0.5, 0, 0.1, 0]}}},
                                    {"brick_wall": {"model": {"law": [4, 0, -0.1, 0]}}}, {"brick_wall": {"thickness_m": 0, "rt_thickness_m": 0}}, {"brick_wall": {"scattering": {"S": "much"}}}])
def test_changed_materials_that_cannot_be_used_are_named(site, change):
    said, = still(material_overrides=change).mistakes()
    assert said.startswith(f"Changed materials: the values of {next(iter(change))} cannot be used")
    fine = still(material_overrides={"lawn_ground": {"model": {"table": {"3.5": [4, 0.01], "28": [3, 1]}}}}, system={"carrier_hz": 60e9})
    assert fine.mistakes() == [] and fine.risks()


def test_crowns_far_from_their_data_are_warned_about_in_any_scene(site):
    job = Job({"scene": {"file": "munich"}, "points": [[0, 0, 1.5]], "foliage": {"model": "crowns"}, "system": {"carrier_hz": 60e9}})
    assert any(r.startswith("Tree crowns") for r in job.risks())


def test_a_moved_site_keeps_nothing_that_held_at_its_old_place(site):
    """The users file knows the sectors where the site stood before."""
    file = site / "sectors.json"
    user = {"id": 0, "ue": 0, "ue_seed": 0, "position": [10, 0, 1.5], "los": True, "d2d_m": 10.0, "d3d_m": 13.0}
    file.write_text(json.dumps({"base_stations": [], "probes": [{**user, "id": k, "station": f"M-{k + 1}"} for k in range(3)]}))
    job = still(probes="sectors.json", stations=[{"name": "M", "position": [100, 0, 25], "azimuth_deg": 0, "downtilt_deg": 12, "sectors": 3}])
    assert [(l["station"], l["los"], round(l["d2d_m"])) for l in job.links()] == [(f"M-{k}", None, 90) for k in (1, 2, 3)]


def test_two_plain_stations_at_one_point_share_launches_in_the_estimate(site):
    at = lambda *places: Job({**MOVING, "stations": [{"name": f"S{k}", "position": list(p), "azimuth_deg": 0, "downtilt_deg": 5} for k, p in enumerate(places)]})
    launches = lambda job: estimate(job, 4, 2)["parts"]["finding paths"]
    assert launches(at([0, 0, 10], [0, 0, 10])) == pytest.approx(launches(at([0, 0, 10], [5, 0, 10])) / 2)
