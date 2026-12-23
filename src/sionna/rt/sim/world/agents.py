"""The bodies of a world (people, bicycles, cars) as objects of a Sionna scene, posed at every instant.

Each part of each body is one Sionna object with one material of the library. Sionna moves an object by transforming its
present vertices, so rounding would build up over thousands of instants. Here the vertices of every part are made anew at
each instant from its own fixed mesh (origin on the ground at the footprint's centre, +x forward, +z up), and all parts are
written in one scene update. Each object also gets the velocity of its body, which Sionna adds to the Doppler shift of every
path that touches it (rotation is not modelled). A body that is absent stands 1 km below the ground, out of reach of every
ray, so object ids stay the same for the whole run.
"""
from __future__ import annotations

import numpy as np

PARKED = np.array([0.0, 0.0, -1000.0])


def rot_z(yaw: float) -> np.ndarray:
    """Rotation matrix about the vertical axis."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class AgentObjects:
    """parts: the list made by a world's agent_parts(), one {agent, part, name, entry, ply} per part.
    objs, agent and local hold, per part, its Sionna object, the id of its body, and its vertices in the body's frame."""

    def __init__(self, scene, parts: list[dict], lib: dict, carrier_hz: float):
        import sionna.rt as rt

        from ..propagation.materials import build_material
        material = {e: build_material(lib, e, carrier_hz, name=f"agent-{e}") for e in dict.fromkeys(p["entry"] for p in parts)}
        scene.edit(add=[rt.SceneObject(fname=p["ply"], name=p["name"], radio_material=material[p["entry"]]) for p in parts])
        self.scene, self.parts = scene, parts
        self.objs = [scene.objects[p["name"]] for p in parts]
        self.agent = np.array([p["agent"] for p in parts], int)
        self.keys = [o._mi_mesh.id() + ".vertex_positions" for o in self.objs]
        self.local = [np.array(scene.mi_scene_params[k], np.float64).reshape(-1, 3) for k in self.keys]

    def object_table(self) -> dict:
        """{object id: {name, entry, material, dynamic, agent, part}} for objects.json."""
        return {str(int(o.object_id)): {"name": p["name"], "entry": p["entry"], "material": o.radio_material.name,
                                        "dynamic": True, "agent": int(p["agent"]), "part": p["part"]}
                for o, p in zip(self.objs, self.parts)}

    def set_poses(self, position, yaw, velocity, present) -> None:
        """Put every body where these arrays, indexed by body, say it is; one scene update."""
        import drjit as dr
        import mitsuba as mi
        params = self.scene.mi_scene_params
        for obj, key, local, a in zip(self.objs, self.keys, self.local, self.agent):
            if present[a]:
                vertices = local @ rot_z(float(yaw[a])).T + np.asarray(position[a], float)
                v = np.asarray(velocity[a], float)
            else:
                vertices, v = local + PARKED, np.zeros(3)
            params[key] = dr.ravel(mi.Point3f(*[mi.Float(x) for x in vertices.T.astype(np.float32)]))
            obj.velocity = mi.Vector3f(*[float(x) for x in v])
        params.update()
        self.scene.scene_geometry_updated()
