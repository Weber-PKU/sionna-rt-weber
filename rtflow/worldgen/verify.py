"""Local checks for assets and generated worlds. Run from the site folder with PYTHONPATH=$RTFLOW python -s -m worldgen.verify."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
import yaml
from scipy.stats import truncnorm

from rtlib.materials import load_library
from rtlib.scene import audit_mesh, read_ply
from . import ASSETS, ROOT, WORLDS, World, load_world
from rtlib.paths import site_id
from .check import FIXTURE, Clearance, base_scene, scene_folder
from .generate import Builder, generate
from .crowd import populate


def assets(bind):
    v2, lib = load_library(2), load_library(3)
    for key, entry in v2["entries"].items():
        assert entry == lib["entries"][key]
    added = lib["entries"].keys()-v2["entries"].keys()
    assert len(added) == 4
    assert not any("transmission" in lib["entries"][k] for k in added)
    assert lib["entries"]["vehicle_absorber"]["absorber"]
    index = json.loads((ASSETS/"assets.json").read_text())["assets"]
    parts = {p["name"]: p for a in reversed(list(index.values())) for p in a["parts"]}
    stats = audit_mesh(ASSETS)
    for k, p in parts.items():
        assert sha256((ASSETS/p["ply"]).read_bytes()).hexdigest() == p["sha256"]
        assert stats[k]["open"] == stats[k]["non_manifold"] == 0
        assert stats[k]["triangles"] == p["triangles"]
        print(k, stats[k])
    if bind:
        import sionna.rt as rt
        from rtlib.materials import bind_materials, entry_law
        scene = rt.load_scene()
        scene.frequency = 3.5e9
        placeholders = {k: rt.ITURadioMaterial(name="placeholder-"+k, itu_type="metal", thickness=.006)
                        for k in added}
        objects = [rt.SceneObject(fname=str(ASSETS/p["ply"]), name="agent0__"+k,
                                  radio_material=placeholders[p["material"]]) for k, p in parts.items()]
        scene.edit(add=objects)
        bound = bind_materials(scene, lib, {"placeholder-"+k: k for k in added})
        for k, p in parts.items():
            obj = scene.objects["agent0__"+k]
            assert bound[obj.name] == p["material"]
            assert np.allclose(np.array(obj.position).ravel(), p["aabb_center_m"], atol=1e-6)
            assert obj.mi_mesh.face_count() == p["triangles"]
        for k in sorted(added):
            print("bound", k, entry_law(lib, k, 3.5)[1:])


def crosses(p, q, tri):
    """Moller-Trumbore segment test with endpoints excluded."""
    a, b, c = tri.transpose(1, 0, 2)
    d, e, f = q-p, b-a, c-a
    r = np.cross(d, f)
    det = (r*e).sum(1)
    ok = abs(det) > 1e-12
    inv = np.divide(1, det, out=np.zeros_like(det), where=ok)
    u = ((p-a)*r).sum(1)*inv
    s = np.cross(p-a, e)
    v = (s*d).sum(1)*inv
    t = (s*f).sum(1)*inv
    return (ok & (u >= 0) & (v >= 0) & (u+v <= 1) & (t > 0) & (t < 1)).any()


def events():
    geom = Clearance("rt_t12")
    src = np.r_[geom.bs[2], 10.]
    tri = []
    for ply in sorted((scene_folder()/base_scene(FIXTURE)/"simple").glob("*.ply")):
        v, f = read_ply(ply)
        tri.extend(v[f])
    tri = np.asarray(tri)
    world = load_world("person_crossing")
    dst = world.ue(0).position[0]
    assert not crosses(src, dst, tri)
    body = geom.own["adult"]
    times = np.arange(world.duration_ms+1)
    pos = world.pose(times).position[:, 1]
    blocked = times[[crosses(src, dst, body+p) for p in pos]]
    assert 1000 in blocked and blocked[0] > 0 and blocked[-1] < world.duration_ms
    print("station S blocked [ms]", blocked[0], blocked[-1], len(blocked))
    fixture = json.loads((ROOT/"channels"/site_id()/"probes_shelter_v1.json").read_text())
    panels = np.asarray(fixture["fixture"]["quads"])[:, [[0, 1, 2], [0, 2, 3]]]
    w = load_world("shelter")
    static = []
    for ply in sorted((scene_folder()/FIXTURE/"simple").glob("*.ply")):
        if ply.stem != "glass_shelter":
            v, f = read_ply(ply)
            static.extend(v[f])
    tri = np.asarray(static)
    for tick in range(0, 401, 100):
        dst = w.ue(tick).position[0]
        assert crosses(src, dst, panels[0])
        assert not crosses(src, dst, panels[1:].reshape(-1, 3, 3))
        assert not crosses(src, dst, tri)
        assert not crosses(src, dst, body @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])+w.pose(tick).position[0])
    print("shelter direct path crosses back panel only 5/5")


def audit(w):
    check = Clearance(w.meta["scene"])
    z = w.traj
    assert np.array_equal(w.time_ms, np.arange(0, w.duration_ms+1, 10))
    assert len(w.agent_parts()) == len(set(p["name"] for p in w.agent_parts()))
    intervals = 0
    for i, a in enumerate(w.agents):
        assert a["id"] == i
        mask = z["present"][:, i]
        assert np.array_equal(mask, (w.time_ms >= a["appearance_ms"]) & (w.time_ms <= a["departure_ms"]))
        track = {key: z[key][mask, i] for key in ("position", "velocity", "yaw", "yaw_rate")}
        intervals += mask.sum()-1
        assert check.check(a, track) is None
        if a.get("wait_ms"):
            stopped = np.linalg.norm(track["velocity"], axis=1) < 1e-8
            assert (stopped.sum()-1)*10 == a["wait_ms"]
    for ue in w.ues:
        assert w.agents[ue["agent_id"]]["carries_ue"]
        assert np.array_equal(w.fixed[ue["id"]], np.random.default_rng(1000+ue["ue_seed"]).uniform(-np.pi/2, np.pi/2, 3))
    assert w.meta["triangles"] < 50000
    if "section" in w.meta:
        assert np.all(z["present"][:, w.carriers])
        x, y = z["position"][0, :, :2].T
        local = (x >= -9.4) & (x <= -7) & (y >= 150) & (y <= 180) & z["present"][0]
        assert local.sum() == w.meta["section"]["pedestrians"]
        print("space", 72/local.sum(), "present range", z["present"].sum(1).min(), z["present"].sum(1).max())
    print("intervals checked", intervals)


def controls(tmp):
    cfg = dict(scene="rt_t12", duration_ms=2000, seed=1, ue_mount_m=[.3, 0, 1.3])
    b = Builder(cfg)
    def walker(wp, **kw):
        return dict({"class": "pedestrian", "asset_id": "adult", "waypoints": wp}, **kw)
    turn = walker([[0, 7, -80, 1, 90], [1000, 7.65, -79.35, 1, 0]], carries_ue=True,
                  start_ms=500, end_ms=1500)
    assert b.add(turn) is None
    assert b.add(turn).startswith("agent")
    assert b.add(walker([[0, 0, 0, 0, 0]], carries_ue=False)) is None
    assert b.add(walker([[0, 40, 40, 0, 0]])).startswith("static")
    # Between two clear endpoint samples this deliberately fast segment crosses the origin.
    assert b.add(walker([[0, -1, 0, 200, 0], [10, 1, 0, 200, 0]], end_ms=10)).startswith("agent")
    for spec in [walker([[0, 7, -70, 0, 0]], carries_ue=True, ue_mount_m=[.2, 0, 1.3]),
                 {"class": "car", "asset_id": "car_glass", "waypoints": [[0, 3, 30, 6, 90], [2000, 3, 42, 6, 90]]}]:
        try:
            b.add(spec)
        except ValueError:
            continue
        raise AssertionError("accepted a bad mount or overspeed")
    b.save(tmp, {})
    w = World(tmp)
    assert [w.ue_state(t)[0] for t in [499, 500, 1500, 1501]] == [[], [0], [0], []]
    t = np.arange(501, 1500)
    r = w.ue(t, "heading")
    assert np.max(abs(r.orientation[..., 0]-w.pose(t).yaw[:, :1])) == 0
    for fn in (w.pose, w.ue):
        err = (fn(t+1).position-fn(t-1).position)/.002-fn(t).velocity
        print("central difference max component error", np.max(abs(err)))
        assert np.max(abs(err)) < 2e-6


def summary(agents, law):
    for kind, speed in law["speeds"].items():
        m, sd = speed["mean"], speed["sd"]
        cap = speed.get("cap", np.inf)
        x = np.array([a["cruise_mps"] for a in agents if a["class"] == kind])
        x *= 1 if speed["unit"] == "m/s" else 3.6
        dist = truncnorm(-m/sd, (cap-m)/sd, loc=m, scale=sd)
        assert (x <= cap).all()
        print(kind, len(x), "target / accepted mean and sd, max", np.round([dist.mean(), dist.std(), x.mean(), x.std(), x.max()], 4))
    waits = [a["wait_ms"]/1000 for a in agents if "wait_ms" in a]
    print("wait seconds", dict(sorted(Counter(waits).items())), "mean", np.mean(waits))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", action="store_true", help="also smoke-test Sionna material binding")
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    assets(args.bind)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        controls(tmp)
        for key in ("shelter", "standing_car", "person_crossing", "cyclist_pass", "car_pass",
                    "crowd_A", "crowd_B", "crowd_C", "pilot"):
            generate(WORLDS/(key+".yaml"))
            audit(load_world(key))
        events()
        generate(WORLDS/"crowd_B.yaml", tmp)
        for filename in ["traj.npz", "agents.json"]:
            data = (tmp/filename).read_bytes()
            assert data == (WORLDS/"crowd_B/data"/filename).read_bytes()
            print(filename, sha256(data).hexdigest())
    law = yaml.safe_load((WORLDS/"crowd_v01.yaml").read_text())
    cfg = yaml.safe_load((WORLDS/"crowd_B.yaml").read_text())
    summary(load_world("crowd_B").agents, law)
    agents = []
    for seed in range(args.seeds):
        b = Builder(dict(cfg, seed=seed))
        populate(b, dict(law, level="ABC"[seed % 3]))
        agents.extend(b.agents)
    if agents:
        summary(agents, law)


if __name__ == "__main__":
    main()
