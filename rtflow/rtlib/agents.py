"""Agent objects of a world (people, cyclists, vehicles) in a Sionna scene, posed at each snapshot.

Each part of each agent is one Sionna object with one radio material (library entry; an entry marked
`absorber: true` becomes an AbsorberRadioMaterial). Sionna's position and orientation setters transform the current
vertices incrementally, so rounding would build up over thousands of snapshots. Instead the vertices of every part
are rebuilt at each snapshot from its fixed local mesh (origin on the ground at the footprint centre, +x forward,
+z up), with yaw about +z and the agent's position, and all parts are written in one scene update. Each object gets
the agent's translational velocity, which Sionna adds to the Doppler of every path touching it (rotation is not
modelled). Agents absent at a snapshot are parked 1 km below the ground, out of reach of every ray, so object ids
stay fixed for the whole run.
"""
from __future__ import annotations

import numpy as np

PARK_Z = -1000.0


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class AgentObjects:
    def __init__(self, scene, parts: list[dict], lib: dict, f_hz: float):
        """parts: [{agent, part, name, entry, ply}] as returned by a world's agent_parts()."""
        import mitsuba as mi
        import drjit as dr
        import sionna.rt as rt
        from .materials import build_material
        self.mi, self.dr = mi, dr
        mats, objs = {}, []
        for p in parts:
            e = p["entry"]
            if e not in mats:
                mats[e] = (rt.AbsorberRadioMaterial(f"agent-{e}") if lib["entries"][e].get("absorber")
                           else build_material(lib, e, f_hz, name=f"agent-{e}"))
            objs.append(rt.SceneObject(fname=p["ply"], name=p["name"], radio_material=mats[e]))
        scene.edit(add=objs)
        self.scene, self.parts = scene, parts
        self.objs = [scene.objects[p["name"]] for p in parts]
        self.agent = np.array([p["agent"] for p in parts], int)
        params = scene.mi_scene_params
        self.keys = [o._mi_mesh.id() + ".vertex_positions" for o in self.objs]
        self.local = [np.array(params[k], np.float64).reshape(-1, 3) for k in self.keys]   # as loaded: local frame

    def object_table(self) -> dict:
        """{object id: {name, entry, dynamic, agent, part}} for objects.json."""
        return {str(int(o.object_id)): {"name": p["name"], "entry": p["entry"], "material": o.radio_material.name,
                                        "dynamic": True, "agent": int(p["agent"]), "part": p["part"]}
                for o, p in zip(self.objs, self.parts)}

    def set_poses(self, position, yaw, velocity, present) -> None:
        """Pose every part from its agent's pose (arrays indexed by agent id); one scene update."""
        mi, dr = self.mi, self.dr
        params = self.scene.mi_scene_params
        for k, (key, loc, a) in enumerate(zip(self.keys, self.local, self.agent)):
            if present[a]:
                w = loc @ rot_z(float(yaw[a])).T + np.asarray(position[a], float)
                v = np.asarray(velocity[a], float)
            else:
                w = loc + np.array([0.0, 0.0, PARK_Z]); v = np.zeros(3)
            params[key] = dr.ravel(mi.Point3f(*[mi.Float(w[:, i].astype(np.float32)) for i in range(3)]))
            self.objs[k].velocity = mi.Vector3f(*[float(x) for x in v])
        params.update()
        self.scene.scene_geometry_updated()

    def frames(self, position, yaw, present) -> dict:
        """{object id: (R, t)} of the present agents' parts, for the scatterer keys of pack format 2."""
        return {int(o.object_id): (rot_z(float(yaw[a])), np.asarray(position[a], float))
                for o, a in zip(self.objs, self.agent) if present[a]}
