"""The scene of a run as it stands at a given time: buildings, moving bodies, stations and users.

A Stage is loaded once, from a job and its site or from the folder of a finished run, and then moved to any instant.
Launching (discover.py) and solving (solve.py, diffuse.py) both work on it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import tempfile

import numpy as np

from ..data.devices import ISO_VH, ArraySpec
from ..data.jobspec import Job
from .launch import place_devices
from .objects import ObjectIds


OUT_OF_REACH_M = -2000.0      # where a house goes that is lifted out: below the ground, deeper than absent bodies
LOOK_MS = 10                  # how often the way of the users is looked at for the buildings that they enter; between two looks it is bounded


@dataclass
class Users:
    """The users present at one time, one row each, in the order of their ids."""
    ids: np.ndarray
    position: np.ndarray
    velocity: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)

    def rows(self, ue) -> np.ndarray:
        """The row of every user id in `ue`; all must be present."""
        return np.searchsorted(self.ids, ue)

    def part(self, rows) -> "Users":
        """Some of them: a slice, or the rows in order."""
        return Users(self.ids[rows], self.position[rows], self.velocity[rows])


@dataclass
class Stage:
    """scene: the sionna.rt.Scene. entry_of: object name -> entry of the material library. world: where bodies and users
    are at a time (None: nothing moves). bodies: their objects (None: there are none). ue_ids: the users to trace.
    blockage: what a body does to the paths of others, "cut" or "knife_edge" (propagation/blockage.py). modifiers: what
    else weakens paths, such as the crowns of trees (propagation/__init__.py). houses: the buildings that hold users (world/houses.py),
    None if there are none. scene_xml: the file of the scene, if it is not the one that the job names."""
    scene: object
    stations: list[dict]
    carrier_hz: float
    entry_of: dict
    library: dict
    world: object = None
    bodies: object = None
    ue_ids: np.ndarray | None = None
    blockage: str = "cut"
    modifiers: list = field(default_factory=list)
    diffuse_every_s: float = 0.0          # time between two launches of the diffuse pass
    ids: ObjectIds = None
    houses: object = None
    scene_xml: Path | None = None
    paper: dict | None = None             # what on_paper() was told, where no scene is loaded
    _posed: tuple = field(default=None, repr=False)
    _open: int = field(default=-1, repr=False)
    _folder: object = field(default=None, repr=False)             # keeps the files of a split scene as long as the stage lives

    def __post_init__(self):
        if self.ids is None:
            self.ids = ObjectIds(self.scene)

    # ------------------------------------------------------------------ loading
    @classmethod
    def of_job(cls, job: Job, also_ms=None) -> "Stage":
        """From the site's scene and world, with the materials as the job wants them. also_ms: a time outside the job's window at which its users
        may be in buildings as well."""
        from ..propagation import make_modifiers
        from ..world.scene import load_scene_of
        from ..world.houses import split_scene
        from ..world.world import load_world
        world = load_world(job["world"]) if job.moving else None
        houses, folder, xml = houses_with_users(job, world, also_ms), None, None
        if houses:
            folder = tempfile.TemporaryDirectory(prefix="scene_")
            xml = split_scene(job.scene_xml(), houses, folder.name)
        scene, entry_of = load_scene_of(job, xml)
        library = _library(scene, job["library_version"], job["material_overrides"])
        stage = cls(scene, job.stations(), job["system.carrier_hz"], entry_of, library, blockage=job["blockage"], houses=houses,
                    scene_xml=xml, _folder=folder)
        if job.moving:
            stage._people(world, job["ues"])
            stage.diffuse_every_s = job["diffuse_discovery_ms"] / 1000
        stage.modifiers = make_modifiers(job, scene, stage.world, houses)
        return stage

    @classmethod
    def on_paper(cls, job: Job, about: dict) -> "Stage":
        """For the process that leads several cards and needs none itself: no scene is loaded, nothing can be traced or solved. It knows who is
        where, and of the scene what `about` says, which is about() of the same job in the process of a card."""
        from ..propagation import make_modifiers
        from ..world.world import load_world
        world = load_world(job["world"]) if job.moving else None
        houses = houses_with_users(job, world)
        stage = cls(None, job.stations(), job["system.carrier_hz"], about["entry_of"], {}, world=world, blockage=job["blockage"], houses=houses,
                    ids=ObjectIds.on_paper(about["names"]), scene_xml=about["scene_xml"], paper=about)
        if world is not None:
            stage.ue_ids = _users_wanted(world, job["ues"])
        stage.modifiers = make_modifiers(job, None, world, houses)
        return stage

    def about(self, job: Job) -> dict:
        """What on_paper() must know of the loaded scene, with stable ids."""
        return {"names": self.ids.names, "entry_of": self.entry_of, "scene_xml": self.scene_xml, "transmitting": self.ids.stable(sorted(self.transmitting(job))).tolist(),
                "objects": {plain: self.object_table(plain) for plain in (False, True)}, "materials": self.materials()}

    def transmitting(self, job: Job) -> frozenset:
        """Live ids of what paths of the third pass may go through."""
        from ..propagation import transmitting_ids
        return frozenset(self.paper["transmitting"] if self.paper else transmitting_ids(job, self.scene, self.bodies))

    def object_table(self, materials: bool = False) -> dict:
        """objects.json (records.py). materials: with the electrical properties of each object."""
        from .records import object_table
        return self.paper["objects"][materials] if self.paper else object_table(self, materials)

    def materials(self) -> dict:
        """Of every object of the scene its material and what that is."""
        from .records import material_of
        return self.paper["materials"] if self.paper else {name: {"material": o.radio_material.name, **material_of(o.radio_material)} for name, o in self.scene.objects.items()}

    @classmethod
    def of_run(cls, run) -> "Stage":
        """From the copies that a finished run keeps in its folder (run: sim.data.trackrun.TrackRun), so that its chains
        can be solved again without the site: with the materials it had and with everything that weakened its paths."""
        from ..propagation import modifiers_of_run
        from ..world.scene import load_scene
        about = run.run
        version = about["library_version"]
        scene, entry_of = load_scene(about["scene"], library_version=version, frequency_hz=about["frequency_hz"],
                                     xml=run.dir / "scene" / "scene.xml")
        modifiers = modifiers_of_run(run.dir, scene)
        stage = cls(scene, run.stations, about["frequency_hz"], entry_of,
                    _library(scene, version, about.get("material_overrides")), blockage=about.get("blockage", "cut"),
                    modifiers=modifiers, houses=next((m.houses for m in modifiers if m.name == "buildings"), None))
        stage._people(_world_of_run(run), about.get("ue_ids") or None)
        stage.diffuse_every_s = about["time"]["diffuse_discovery_ms"] / 1000
        stage.ids = ObjectIds.of_run(scene, run.objects)
        return stage

    def _people(self, world, ue_ids):
        """Brings in the moving bodies and the users of a world."""
        from ..world.agents import AgentObjects
        self.world, self.ue_ids = world, _users_wanted(world, ue_ids)
        if world.agent_parts():
            self.bodies = AgentObjects(self.scene, world.agent_parts(), self.library, self.carrier_hz)
        self.ids = ObjectIds(self.scene)                                     # the bodies are objects too

    # ------------------------------------------------------------------ what is in the scene
    @cached_property
    def solver(self):
        import sionna.rt as rt
        return rt.PathSolver()

    @cached_property
    def body_ids(self) -> np.ndarray:
        """Live object ids of the moving bodies' parts."""
        return np.array([] if self.bodies is None else [int(o.object_id) for o in self.bodies.objs], np.int64)

    def agent_of(self, objects: np.ndarray) -> np.ndarray:
        """The agent that each of these live objects is a part of, -1 where it is none."""
        table = np.full(max(objects.max(initial=0), self.body_ids.max(initial=0)) + 1, -1, np.int64)
        if self.bodies is not None:
            table[self.body_ids] = self.bodies.agent
        return np.where(objects >= 0, table[objects], -1)

    def names_absent(self, objects: np.ndarray, pose) -> np.ndarray:
        """Which chains with these live objects [N, depth] touch a body that is not in the scene in this pose. Such a body
        lies far below the ground until it comes back, so nothing that it does there is a path."""
        if self.bodies is None:
            return np.zeros(len(objects), bool)
        agent = self.agent_of(objects)
        return ((agent >= 0) & ~np.asarray(pose.present, bool)[agent]).any(1)

    @cached_property
    def body_boxes(self) -> np.ndarray:
        """The box of every body in its own frame (propagation/blockage.py)."""
        from ..propagation.blockage import body_boxes
        return body_boxes(self.bodies.local, self.bodies.agent, int(self.bodies.agent.max()) + 1)

    @property
    def shades(self) -> bool:
        """Bodies weaken the paths near them instead of cutting them."""
        return self.blockage == "knife_edge" and self.bodies is not None

    # ------------------------------------------------------------------ at a time
    def pose(self, t_ms, bodies: bool = True):
        """Moves the bodies to where they are at t_ms, or out of the scene. Returns their pose (None: no bodies)."""
        if self.bodies is None:
            return None
        if self._posed is None or self._posed[:2] != (t_ms, bodies):
            pose = self.world.pose(t_ms)
            present = pose.present if bodies else np.zeros_like(pose.present)
            self.bodies.set_poses(pose.position, pose.yaw, pose.velocity, present)
            self._posed = (t_ms, bodies, pose)
        return self._posed[2]

    def rooms(self, position: np.ndarray, number: int = 1) -> list[tuple[int, np.ndarray]]:
        """The users at these positions [n, 3] by the house that they are in: [(house, their rows)], -1 for those outside, who come
        first. Rays to the users of a house and their chains need it out of the scene: open_house(). number: of the pass. The
        third one goes through glass only and finds nothing inside buildings, so it takes everybody with all houses closed."""
        everybody = np.arange(len(position))
        if not self.houses or number == 3 or not len(position):
            return [(-1, everybody)]
        at = self.houses.at(position)
        return [(int(k), everybody[at == k]) for k in np.unique(at)]

    def open_house(self, k: int) -> None:
        """Lifts house k out of the scene, and puts the one back that was out before. -1: all stand in their places."""
        if k == self._open:
            return
        import drjit as dr
        import mitsuba as mi
        params = self.scene.mi_scene_params
        for house, away in ((self._open, 0.0), (k, OUT_OF_REACH_M)):
            for key, vertices in self._pieces.get(house, []):
                params[key] = dr.ravel(mi.Point3f(*[mi.Float(x) for x in (vertices + [0, 0, away]).T.astype(np.float32)]))
        params.update()
        self.scene.scene_geometry_updated()
        self._open = k

    @cached_property
    def _pieces(self) -> dict:
        """house -> [(key of the vertices in the scene, the vertices where they belong)]; made while all stand there."""
        from ..world.houses import piece_of
        out = {}
        for name, obj in self.scene.objects.items():
            if self.houses and (k := piece_of(name)) >= 0:
                key = obj._mi_mesh.id() + ".vertex_positions"
                out.setdefault(k, []).append((key, np.array(self.scene.mi_scene_params[key], np.float64).reshape(-1, 3)))
        return out

    def users(self, t_ms) -> Users:
        """The traced users that are present at t_ms."""
        ids, position, velocity, _ = self.world.ue_state(t_ms)
        ids = np.asarray(ids, np.int64)
        order = np.argsort(ids)
        order = order[np.isin(ids[order], self.ue_ids)]
        return Users(ids[order], np.asarray(position)[order], np.asarray(velocity)[order])

    def place(self, stations: list[dict], users: Users, ports: ArraySpec = ISO_VH, orientation=None):
        """Puts stations (upright, or all with `orientation`) and users into the scene as its radio devices."""
        turned = np.zeros(3) if orientation is None else orientation
        place_devices(self.scene, [{**s, "orientation": turned} for s in stations], users.position, users.velocity,
                      ports, ISO_VH)


def _users_wanted(world, ue_ids) -> np.ndarray:
    """The users to trace, in order: these, or all of the world."""
    known = [int(u) for u in world.ue_ids()]
    missing = sorted(set(map(int, ue_ids or [])) - set(known))
    if missing:
        raise SystemExit(f"the world has no users {missing}")
    return np.array(sorted(set(map(int, ue_ids)) if ue_ids is not None else known), np.int64)


def houses_with_users(job: Job, world, also_ms=None):
    """The buildings that a job opens and in which one of its users is at some time of its window, or at also_ms (world.houses.Houses), None if there is
    none. A building that somebody only comes within a hand's breadth of may be among them; that changes nothing for anybody."""
    from ..world.houses import Houses
    houses = Houses.of_job(job)
    if houses is None:
        return None
    if world is None:
        held = houses.holding([link["position"] for link in job.links()])
    else:
        times = [*range(job["window.start_ms"], job["window.stop_ms"], LOOK_MS), job["window.stop_ms"], *([] if also_ms is None else [also_ms])]
        seen, wanted = [], None if job["ues"] is None else set(job["ues"])
        for t in times:
            ids, position, velocity, _ = world.ue_state(t)
            seen += [(*p, np.linalg.norm(v)) for u, p, v in zip(ids, np.asarray(position, float), np.asarray(velocity, float)) if wanted is None or int(u) in wanted]
        seen = np.array(seen, float).reshape(-1, 4)
        held = houses.holding(seen[:, :3], 0.01 + 1.5 * seen[:, 3] * LOOK_MS / 1000)         # as far as somebody may get until the next look
    return held if len(held) else None


def _library(scene, version: int, overrides: dict | None) -> dict:
    """The material library with the values that a job gives some entries anew, which the scene's surfaces then have as well."""
    from ..propagation.materials import bind_materials, load_library
    library = load_library(version, overrides=overrides)
    if overrides:
        # new names, as Sionna needs a name of its own for every material
        before = scene.radio_materials
        bind_materials(scene, library, {e: e for e in library["entries"]}, suffix="~override")
        # What no surface has any more goes: with it in the scene, solving on the processor ended in an error of Dr.Jit (not on a graphics card)
        scene.remove([name for name, material in before.items() if name in scene.radio_materials and not material.is_used])
    return library


def _world_of_run(run):
    """The world of a run from the run's own copy (world/, scene/agents/)."""
    from ..world.world import load_world
    spec, folder = run.run["world"]["spec"], Path(run.dir)
    if spec.get("kind") != "generated" or not (folder / "world" / "traj.npz").exists():
        return load_world(spec)                           # test worlds are described by the spec itself
    from ..world.generated import GeneratedWorld
    parts = [{"agent": int(o["agent"]), "part": o["part"], "name": o["name"], "entry": o["entry"],
              "ply": str(folder / "scene" / "agents" / f"{o['part']}.ply")}
             for _, o in sorted(run.objects.items(), key=lambda kv: int(kv[0])) if o.get("dynamic")]
    return GeneratedWorld(folder / "world", spec.get("ue_orientation", "random"), parts=sorted(parts, key=lambda p: p["agent"]))
