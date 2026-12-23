"""Scenes of a few plates in the air, so small that every path in them is known."""
from types import SimpleNamespace

import numpy as np

from sionna.rt.sim.engine.stage import Stage
from sionna.rt.sim.propagation.materials import load_library
from sionna.rt.sim.world.agents import AgentObjects
from sionna.rt.sim.world.mesh import write_ply

CARRIER_HZ = 3.5e9
GLASS = {"relative_permittivity": 6.3, "conductivity": 0.02, "thickness": 0.01, "scattering_coefficient": 0.0}
METAL = {"relative_permittivity": 1.0, "conductivity": 1e7, "thickness": 0.1, "scattering_coefficient": 0.0}


def plate(folder, name: str, corner, along, up) -> str:
    """A file with a parallelogram of two triangles."""
    corner, along, up = (np.asarray(v, float) for v in (corner, along, up))
    vertices = np.array([corner, corner + along, corner + along + up, corner + up])
    write_ply(folder / f"{name}.ply", vertices, np.array([[0, 1, 2], [0, 2, 3]]))
    return str(folder / f"{name}.ply")


def walls(folder, name: str, outline: list, height: float) -> str:
    """A file with upright walls along the points (x, y) of an outline, one mesh, so that they meet in wedges."""
    foot = np.array([[*p, 0.0] for p in outline], float)
    vertices, n = np.concatenate([foot, foot + [0, 0, height]]), len(outline)
    write_ply(folder / f"{name}.ply", vertices, np.array([t for k in range(n - 1) for t in ([k, k + 1, n + k + 1], [k, n + k + 1, n + k])]))
    return str(folder / f"{name}.ply")


class World:
    """Users that stand still, and bodies that stand still while they are there. present: function of time -> mask of bodies."""
    kind = "test"

    def __init__(self, users, bodies: list[dict] = (), present=None):
        self.users, self.bodies, self.present = np.asarray(users, float), list(bodies), present or (lambda t: [True] * len(bodies))

    def ue_ids(self):
        return range(len(self.users))

    def ue_state(self, t_ms):
        return self.ue_ids(), self.users, np.zeros_like(self.users), np.zeros_like(self.users)

    def pose(self, t_ms):
        n = len(self.bodies)
        return None if not n else SimpleNamespace(position=np.zeros((n, 3)), yaw=np.zeros(n), velocity=np.zeros((n, 3)),
                                                  present=np.array(self.present(t_ms), bool))


def make_stage(surfaces: dict, station, world: World) -> Stage:
    """surfaces: {name: (file, properties of its material)}. Bodies of the world: {file, entry of the material library}."""
    import sionna.rt as rt
    scene = rt.load_scene()
    scene.frequency = CARRIER_HZ
    scene.edit(add=[rt.SceneObject(fname=file, name=name, radio_material=rt.RadioMaterial(f"of-{name}", **material))
                    for name, (file, material) in surfaces.items()])
    bodies = None
    if world.bodies:
        parts = [{"agent": k, "part": "all", "name": f"body-{k}", "entry": b["entry"], "ply": b["file"]} for k, b in enumerate(world.bodies)]
        bodies = AgentObjects(scene, parts, load_library(3), CARRIER_HZ)
    return Stage(scene, [{"name": "A", "position": list(station), "orientation": [0.0, 0.0, 0.0]}], CARRIER_HZ, {}, {},
                 world=world, bodies=bodies, ue_ids=np.arange(len(world.users)))


def live(stage: Stage, name: str) -> int:
    return int(stage.scene.objects[name].object_id)


def chain_table(rows: list[tuple]) -> dict:
    """The table of chains given as (user, [(type, live object, triangle), ...], edge), padded to the longest."""
    depth = max(len(steps) for _, steps, _ in rows)
    padded = [[*steps, *[(0, -1, -1)] * (depth - len(steps))] for _, steps, _ in rows]
    of = lambda k, t: np.array([[step[k] for step in steps] for steps in padded], t).reshape(len(rows), depth)
    return {"ue": np.array([r[0] for r in rows], np.int64), "types": of(0, np.uint8), "objects": of(1, np.int64), "prims": of(2, np.int64),
            "le": np.array([r[2] for r in rows], np.int64)}


def scene_file(folder, surfaces: dict) -> str:
    """A scene file with {name: (mesh file, entry of the material library)}. Its materials carry the names of the entries, as in an
    export of a site, so that a job can change them and name those that may transmit."""
    made = {"concrete_wall": ("concrete", 0.3), "glass_shelter": ("glass", 0.01), "concrete_ground": ("concrete", 1.0)}
    materials = [f'<bsdf type="itu-radio-material" id="mat-{e}"><string name="type" value="{made[e][0]}"/><float name="thickness" value="{made[e][1]}"/></bsdf>'
                 for e in sorted({entry for _, entry in surfaces.values()})]
    shapes = [f'<shape type="ply" id="mesh-{name}"><string name="filename" value="{file}"/><boolean name="face_normals" value="true"/>'
              f'<ref id="mat-{entry}" name="bsdf"/></shape>' for name, (file, entry) in surfaces.items()]
    (folder / "scene.xml").write_text("\n".join(['<scene version="2.1.0">', *materials, *shapes, "</scene>"]), encoding="utf-8")
    return str(folder / "scene.xml")
