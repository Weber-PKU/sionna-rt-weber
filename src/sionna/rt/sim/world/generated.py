"""Generated worlds (world/gen makes them) as a run needs them: where every body and user is, and what the bodies are made of.

A world is two files in channels/<site>/worlds/<id>/data/, or in the world/ folder of a run:
    agents.json  the bodies (asset, class, when present, where their user's device sits) and the users (body, seed)
    traj.npz     time_ms [T], present [T, bodies], position and velocity [T, bodies, 3], yaw and yaw_rate [T, bodies]
data/users.py reads them and says how a body moves between two samples.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..data.site import site_id, site_root
from ..data.users import STEP_MS, Trajectories

DT = STEP_MS / 1000


def worlds_folder() -> Path:
    return site_root() / f"channels/{site_id()}/worlds"


def world_data(world_id: str) -> Path:
    """The folder with the two files of a world of the current site."""
    return worlds_folder() / world_id / "data"


def assets_folder() -> Path:
    """The shapes of the bodies, assets.json and its PLY files: the site's own if there is a site and it has them, else those of
    world/bodies/."""
    own = site_root() / f"modeling/{site_id()}/bodies" if site_root(required=False) else None
    return own if own and (own / "assets.json").exists() else Path(__file__).with_name("bodies")


class GeneratedWorld(Trajectories):
    """data: the folder with the two files. parts: the bodies' meshes as agent_parts() gives them, for a run that keeps its
    own copy; without it they come from assets_folder()."""
    kind = "generated"

    def __init__(self, data, policy: str = "random", parts: list[dict] | None = None):
        super().__init__(data, policy)
        self.parts = parts

    def ue_ids(self) -> list[int]:
        return [u["id"] for u in self.ues]

    def ue_state(self, t_ms):
        s = self.users(t_ms)
        return s.ids, s.position, s.velocity, s.orientation

    def agent_parts(self) -> list[dict]:
        if self.parts is not None:
            return self.parts
        folder = assets_folder()
        assets = json.loads((folder / "assets.json").read_text())["assets"]
        return [dict(agent=a["id"], part=p["name"], name=f"agent{a['id']}__{p['name']}", entry=p["material"],
                     ply=str(folder / p["ply"]), aabb_center_m=p["aabb_center_m"])
                for a in self.agents for p in assets[a["asset_id"]]["parts"]]

    def describe(self) -> dict:
        return {**self.meta, "kind": self.kind, "ue_orientation": self.orientation,
                "ues": [{**u, "carrier": u["agent_id"], "mount_m": self.agents[u["agent_id"]]["ue_mount_m"]} for u in self.ues]}
