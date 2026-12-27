"""The job file: what a run is to simulate. Its fields are described in fields.py.

    job = Job.load("my_run.json")              refused with every mistake named, before anything is computed
    job = Job.new_still("my_run", users="channels/x/links.json", scene={...})        every production setting written out
    job = Job.new_moving("my_run", world="crowd", start_ms=0, stop_ms=2000, scene={...})
    job["pass1.max_depth"]                     a field, or what applies when it is left out
    job.mistakes(), job.risks()                what is wrong with it, and what to be careful with
    job.stations(), job.links()                who transmits to whom, resolved from the site's files
    job.estimate()                             hours and disk

A job is a JSON object. One with a "world" is a moving scene, any other a still one. Paths in it are relative to the site
folder (site.py), which is also where its scene, layout and worlds are. A job on a scene.file needs no site.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import fields, site
from .devices import ArraySpec
from .fields import about, either, label
from .files import is_file_name, strict, write_text
from .tracing import GuardConfig, TraceConfig
from .users import random_orientation

SIONNA_SCENES = site.CODE.parent / "scenes"
STATION_FIELDS = ("position", "azimuth_deg", "downtilt_deg")
SECTORS = (1, 3)                       # what a station may have; each looks 360 / sectors degrees further than the one before
USER_FIELDS = {"id", "ue", "ue_seed", "station", "position"}            # what each row of a users file needs
# What each pass is made for: without any of these switched on, its launches find nothing, for the reason said
FINDS = {1: (("los", "specular_reflection", "diffraction"), "Line of sight, specular reflection and diffraction are off, so the launches for main paths find nothing"),
         2: (("diffuse_reflection",), "Diffuse scattering is off, so the launches for diffuse paths find nothing"),
         3: (("refraction",), "Transmission through glass is off, so the launches for paths through glass find nothing")}
OPEN_THEM = 'To let waves into buildings, say how their walls are, as in "buildings": {"high_loss_share": 0.5}.'
# Times that must be multiples of another one, in the order in which fitted() moves them
MULTIPLES = (("diffuse_discovery_ms", "discovery_ms"), ("preview_ms", "diffuse_discovery_ms"), ("block_ms", "discovery_ms"), ("lookahead_ms", "discovery_ms"))
BETWEEN = {"discovery_ms": "between launches", "diffuse_discovery_ms": "between launches for diffuse paths", "preview_ms": "between previews"}


class JobError(ValueError):
    """The job cannot run; the message names every mistake."""


class Job:
    """A job file. `fields` holds it as written."""

    def __init__(self, given: dict, root: Path | str | None = None):
        """root: the site folder, by default the one the current folder belongs to."""
        if not isinstance(given, dict):
            raise JobError("a job is a JSON object")
        self.fields, self._root = given, root

    # -------------------------------------------------------------------------------------------- make, read, write
    @classmethod
    def load(cls, path, root=None) -> "Job":
        """Read a job file; JobError names what is wrong with it."""
        try:
            job = cls(json.loads(Path(path).read_text(encoding="utf-8")), root)
        except (OSError, ValueError) as e:
            raise JobError(f"cannot read the job {path}: {e}") from None
        job.check()
        return job

    @classmethod
    def new_still(cls, name: str, users: str | list, scene: dict, root=None, **more) -> "Job":
        """A still scene with the production settings. users: a users file of the site, or points [[x, y, z], ...]."""
        who = {"points": users} if isinstance(users, list) else {"probes": users}
        return cls({**_production(name, scene), **who, **_passes(scene), **fields.defaults("", "static"),
                    "vertex_top": {"pass1": None, **fields.defaults("vertex_top", "static")}, **more}, root)

    @classmethod
    def new_moving(cls, name: str, world: str | dict, start_ms: int, stop_ms: int, scene: dict, root=None, **more) -> "Job":
        """A moving scene with the production settings. world: the id of a world of the site, or a whole "world" object."""
        what = world if isinstance(world, dict) else {"kind": "generated", "id": world, "ue_orientation": "random"}
        return cls({**_production(name, scene), "world": what, "window": {"start_ms": start_ms, "stop_ms": stop_ms}, **_passes(scene),
                    **fields.defaults("", "tracked"), **more}, root)

    def place(self) -> Path:
        """Where the site keeps this job."""
        return self.root / "jobs" / ("track" if self.moving else "static") / f"{self['name']}.json"

    def save(self, path=None, overwrite: bool = False) -> Path:
        """Check the job and write it to `path`, by default to its place in the site. A file that is there already is an error, even
        if another process made it this very moment; overwrite=True replaces it."""
        self.check()
        path, text = Path(path or self.place()), json.dumps(self.fields, indent=1, ensure_ascii=False) + "\n"
        if overwrite:
            write_text(path, text)
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(path, "x", encoding="utf-8", newline="\n") as f:
                f.write(text)
        except FileExistsError:
            raise JobError(f"{path} exists; choose another name, or say that it may be overwritten") from None
        return path

    # -------------------------------------------------------------------------------------------- settings
    def __getitem__(self, path: str):
        """A field by its dotted path, or what applies when the job leaves it out. The path of an object ("scene") gives it as
        written, {} or, for something the job then does not have, None."""
        return self.site() if path == "site" else fields.given(self.fields, path)

    @property
    def root(self) -> Path:
        """The site folder."""
        return Path(self._root) if self._root is not None else site.site_root()

    @property
    def moving(self) -> bool:
        """A moving scene (the job has a world)."""
        return "world" in self.fields

    @property
    def scope(self) -> str:
        return "tracked" if self.moving else "static"

    def site(self) -> str:
        """The id of the site; a job on a scene.file is at a site of the scene's name unless it says otherwise."""
        own = Path(self["scene.file"]).stem if self["scene.file"] else None
        return self.fields.get("site") or own or json.loads((self.root / ".rtsite").read_text(encoding="utf-8"))["site"]

    def trace(self, number: int) -> TraceConfig | None:
        """The launch settings of a pass (1, 2 or 3), None if the job does not make it."""
        if not self.fields.get(f"pass{number}"):
            return None
        return TraceConfig(**{k: self[path] for k in TraceConfig.__dataclass_fields__ if (path := f"pass{number}.{k}") in fields.BY_PATH})

    def guard(self) -> GuardConfig:
        """The settings that catch a launch with too few paths."""
        return GuardConfig(**{k: self[f"guard.{k}"] for k in GuardConfig.__dataclass_fields__})

    def system(self) -> dict:
        """Carrier, frequency grid and antennas: {carrier_hz, num_prb, scs_hz, rbg_size, panel, ue}."""
        antenna = lambda which: ArraySpec(**{k: self[f"system.{which}.{k}"] for k in ArraySpec.__dataclass_fields__})
        return {"carrier_hz": float(self["system.carrier_hz"]), "num_prb": int(self["system.num_prb"]), "scs_hz": float(self["system.scs_hz"]),
                "rbg_size": int(self["system.rbg_size"]), "panel": antenna("panel"), "ue": antenna("ue")}

    def fitted(self) -> "Job":
        """The job with the times that must be multiples of discovery_ms moved up to the next one that is, and, where the run does not
        begin at 0, to one that its start is a multiple of."""
        every, start = self["discovery_ms"], self["window.start_ms"] if self.moving else 0
        if not self.moving or any(isinstance(x, bool) or not isinstance(x, int) or x < low for x, low in ((every, 1), (start, 0))):
            return self
        out = Job(dict(self.fields), self._root)
        for name, base in MULTIPLES:
            meets_start = name in ("diffuse_discovery_ms", "preview_ms")
            out.fields[name] = _next_multiple(int(self[name]), out[base], start if meets_start else 0)
        return out

    # -------------------------------------------------------------------------------------------- who and where
    def stations(self) -> list[dict]:
        """The stations that transmit: [{name, position, orientation, azimuth_deg, downtilt_deg}], orientation in rad. One with sectors stands here as
        one station for each of them, <name>-1 and so on, with its name as `site` and the number as `sector`."""
        chosen = self["stations"]
        plan = {} if self["scene.file"] else {b["name"]: b for b in self._layout()}
        out = []
        for s in plan if chosen is None else [chosen] if isinstance(chosen, str) else chosen:
            own = s if isinstance(s, dict) else {"name": s}
            strange = sorted(set(own) - {"name", *STATION_FIELDS, "sectors", "orientation", "panel"})               # the last two as `sim options` lists them
            if strange:
                raise JobError(f"Station {own.get('name')} has no field {either(strange)}. Take {either(['name', *STATION_FIELDS, 'sectors'])}.")
            base = plan.get(own.get("name"))
            lacking = [k for k in STATION_FIELDS if k not in own] if base is None else []
            if lacking:
                raise JobError(f"Station {own.get('name')} is not one of the site's" + (f". A new one needs {' and '.join(lacking)} as well." if isinstance(s, dict) else
                               f" ({', '.join(plan)}). Take one of them, or give the new one with its position, azimuth_deg and downtilt_deg."))
            out += _sectors(_station({**(base or {}), **own}, turned=base is None or bool({"azimuth_deg", "downtilt_deg"} & set(own))))
        return out

    def _layout(self) -> list[dict]:
        """The stations of the job's stations or users file, or of the newest one of the site, else of its newest layout."""
        file = self["stations_file"] or (self["probes"] if not self.moving else None) or next(iter(site.links_files(self.root, self.site())), None)
        if file and (self.root / file).exists():
            return [_station(b) for b in json.loads((self.root / file).read_text(encoding="utf-8"))["base_stations"]]
        from sionna.rt.sim.world.layout import base_stations, load_layout
        return [_station(b) for b in base_stations(load_layout(self.site(), None, self.root))]

    def links(self) -> list[dict]:
        """The links of a still scene, one per station and user, by increasing id: {id, station, ue, position, ue_orientation,
        d2d_m, d3d_m} and what the users file says of them (class, road, los, ...). A user in a building that the job opens also
        has its building, floor and walls (the kind)."""
        stations, houses = self.stations(), self.houses()
        rows = self._placed(stations) if self["points"] is not None else self._from_file(stations)
        at = {s["name"]: np.asarray(s["position"], float) for s in stations}
        for r in rows:
            away = np.asarray(r["position"], float) - at[r["station"]]
            r["ue_orientation"] = random_orientation(r["ue_seed"]).tolist()
            r.update({k: v for k, v in (("d2d_m", float(np.hypot(*away[:2]))), ("d3d_m", float(np.linalg.norm(away)))) if r.get(k) is None})
        if houses is not None and rows:
            for r, k in zip(rows, houses.at([r["position"] for r in rows])):
                if k >= 0:
                    r.update(building=houses[k].name, floor=int(r["position"][2] // houses[k].storey_m) + 1, walls=houses[k].kind)
        return sorted(rows, key=lambda r: r["id"])

    def houses(self):
        """The buildings of the site as this job lets waves into them (world.houses.Houses), None if it does not."""
        from sionna.rt.sim.world.houses import Houses
        return Houses.of_job(self)

    def _placed(self, stations: list) -> list[dict]:
        houses = self.houses() if any(isinstance(p, dict) for p in self["points"]) else None
        return [{"id": u * len(stations) + s, "ue": u, "ue_seed": u, "station": b["name"], "position": p}
                for u, p in enumerate(_point(p, houses) for p in self["points"]) for s, b in enumerate(stations)]

    def _from_file(self, stations: list) -> list[dict]:
        """The users of the probes file, thinned as the job asks. A station the file does not know gets every user of the file, a sector those of its site."""
        file = json.loads((self.root / self["probes"]).read_text(encoding="utf-8"))
        lacking = USER_FIELDS - set(file["probes"][0])
        if lacking:
            raise JobError(f"The users of {self['probes']} lack {', '.join(sorted(lacking))}: write the file again with `sim users`")
        moved = {s["name"] for s in (self["stations"] or []) if isinstance(s, dict)}
        free, out = max(p["id"] for p in file["probes"]) + 1, []
        for b in stations:
            own = [p for p in file["probes"] if p["station"] == b["name"]]
            if not own:                                                         # a new station: the file's users, new link ids. A sector has those of its site
                of_site = [p for p in file["probes"] if p["station"] == b.get("site")]
                users = {tuple(p["position"]): p for p in of_site or file["probes"]}.values()
                own = [{**p, "id": free + k} for k, p in enumerate(users)]
                free += len(own)
            if b["name"] in moved or b.get("site") in moved or own[0]["station"] != b["name"]:            # what the file says of the old place does not hold
                own = [{**p, "station": b["name"], "los": None, "d2d_m": None, "d3d_m": None} for p in own]
            out += self._thinned(own)
        return out

    def _thinned(self, probes: list) -> list[dict]:
        probes = [dict(p) for p in probes[:self["max_users"]]]
        return probes[self["part"][0]::self["part"][1]] if self["part"] else probes

    def estimate(self, cards: int = 1) -> dict:
        """Hours and disk the job will take on so many graphics cards (estimate.py)."""
        from .estimate import estimate
        return estimate(self, cards=cards)

    # -------------------------------------------------------------------------------------------- the same job
    def differences(self, other: "Job") -> list[str]:
        """The fields that decide the result and in which two jobs differ. A field that is left out has its default."""
        one, two = (Job(strict(j.fields), j._root) for j in (self, other))                          # as they come back from a file
        passes = [name for name in ("pass1", "pass2", "pass3") if bool(one.fields.get(name)) != bool(two.fields.get(name))]
        paths = [path for path in fields.BY_PATH if path.split(".")[0] not in (*passes, *fields.OF_NO_EFFECT)]
        if one.fields.get("site") == two.fields.get("site") or None in (one.fields.get("site"), two.fields.get("site")) and site.site_root(required=False) is None:
            paths.remove("site")                                # a job that names none is at the current site, if there is one
        whole = {*one.fields, *two.fields} - {path.split(".")[0] for path in fields.BY_PATH} | set(fields.OPEN)
        return [*passes, *(path for path in paths if one[path] != two[path]),
                *(key for key in sorted(whole) if one.fields.get(key) != two.fields.get(key))]

    def same_as(self, other: "Job") -> bool:
        """Whether two jobs give the same result, whatever their notes say and wherever they run."""
        return not self.differences(other)

    # -------------------------------------------------------------------------------------------- the check
    def check(self, root=None):
        """Raise JobError naming every mistake. root: look for the files in this site folder instead of the job's own."""
        bad = (self if root is None else Job(self.fields, root)).mistakes()
        if bad:
            raise JobError(f"the job {self.fields.get('name', '')} cannot run:\n" + "\n".join("  - " + b for b in bad))

    def risks(self) -> list[str]:
        """Settings that will run but give a result to be careful with."""
        mirrors, diffuse = self["pass2.specular_reflection"], []
        if self.trace(2) and self["scene.file"]:
            diffuse = [about("Diffuse scattering: the surfaces of a scene of Sionna keep their own materials, which do not scatter, so it finds nothing. Switch it off.", "pass2")]
        elif self.trace(2) and not mirrors:
            diffuse = self._all_scatter()
        return fields.risks(self.fields, self.scope, apart_from=() if mirrors else ("pass2.specular_suffixes",)) + self._borrowed() + diffuse + self._behind_glass()

    def _behind_glass(self) -> list[str]:
        """Users in a car are reached through its windows only, in the third pass."""
        if not self.moving or self["world.kind"] != "generated":
            return []
        from sionna.rt.sim.world.generated import assets_folder
        try:
            world = json.loads((self.root / f"channels/{self.site()}/worlds/{self['world.id']}/data/agents.json").read_text(encoding="utf-8"))
            assets = json.loads((assets_folder() / "assets.json").read_text(encoding="utf-8"))["assets"]
            cars = {a["asset_id"] for a in (world["agents"][u["agent_id"]] for u in world["ues"] if not self["ues"] or u["id"] in self["ues"]) if a["class"] == "car"}
            panes = {p["material"] for c in cars for p in assets[c]["parts"]} & set(fields.SHEETS)
        except (OSError, KeyError, ValueError, site.SiteError):                # it has no world yet, which mistakes() says
            return []
        named = set(self["pass3.transmit_entries"] or []) if self.trace(3) else set()
        if not panes or named & {name for name in fields.SHEETS if name.startswith("vehicle_")}:                 # one kind of pane opens the whole car
            return []
        listed = " and ".join(sorted(panes))
        return [about(f"Users sit in cars ({', '.join(sorted(cars))}) whose windows let no waves in, so they get no paths. Launch through glass as well, with {listed} among the panes.",
                      "pass3", "pass3.transmit_entries")]

    def _all_scatter(self) -> list[str]:
        """What it means that a wall can only scatter: with 4 million rays, 5.1 million diffuse paths instead of 0.4 million (campus, 2 users)."""
        rays, few = fields.BY_PATH["pass2.samples_per_src"], fields.BY_PATH["pass2.samples_per_src"]["risky_below"]
        less = f" Take {fields.shown(rays, few)} per launch for them." if self["pass2.samples_per_src"] > few else ""
        return [about("Diffuse scattering without specular reflection: every ray that meets a wall scatters, so the same rays find over ten times as many "
                      f"diffuse paths. They take more time and more of the disk than estimated.{less}", "pass2.samples_per_src", "pass2.specular_reflection")]

    def mistakes(self, files: bool = True) -> list[str]:
        """Everything that is wrong with the job; an empty list: it can run. files=False looks at the job alone, not at this
        engine and the files of the site."""
        bad = fields.mistakes(self.fields, self.scope) + self._identity()
        if bad:
            return bad                                                          # the rules below read fields of the right kind
        bad = self._times() if self.moving else self._users()
        return bad or (self._engine() + self._sheets() + self._files() if files else [])

    def _identity(self) -> list[str]:
        bad, name = [], self.fields.get("name")
        if not is_file_name(name) or "." in name:
            bad.append(about("Give the run a name of letters, digits, - and _ only: it names the project folder.", "name"))
        bad += self._ways()
        if self.fields.get("foliage") and not self["foliage.model"]:
            bad.append(about('Tree crowns: their model is missing. Write "crowns", the only one there is.', "foliage.model"))
        if self.trace(2) and self["pass2.specular_suffixes"] and self["pass2.refraction"]:
            bad.append(about(f"“{label('pass2.specular_suffixes')}” and transmission in the diffuse paths cannot go together: switch one of them off.",
                             "pass2.specular_suffixes", "pass2.refraction"))
        if self.trace(3) and not self["pass3.transmit_entries"]:
            bad.append(about(f"Transmission through glass: choose at least one kind of pane, {either(fields.in_words(fields.BY_PATH['pass3.transmit_entries']))}, "
                             "or switch it off.", "pass3.transmit_entries"))
        return bad

    def _ways(self) -> list[str]:
        """A run needs at least one way for waves to travel, and a pass without any would launch rays for nothing."""
        finds = {n: bool(self.trace(n)) and any(self[f"pass{n}.{way}"] for way in ways) for n, (ways, _) in FINDS.items()}
        if not finds[1] and not finds[2]:
            return [about("Every way for waves to travel is off. Switch on line of sight, specular reflection, diffraction or diffuse scattering"
                          + (", which transmission through glass only adds to." if finds[3] else "."), "pass1", "pass2")]
        return [about(f"{why}: switch it on, or leave these launches out (null).", f"pass{n}") for n, (_, why) in FINDS.items() if self.trace(n) and not finds[n]]

    def _engine(self) -> list[str]:
        oldest = self["sionna_rt"]
        return [] if site.engine_suffices(oldest) else [about(f"The job needs the engine {oldest} or a later build of it, and this one is {site.engine_version()}: "
                                                              "update the engine.", "sionna_rt")]

    def _sheets(self) -> list[str]:
        """Materials that the third pass may not go through. A run would find out only after its first passes."""
        if not self.trace(3):
            return []
        from sionna.rt.sim.propagation.materials import load_library
        from sionna.rt.sim.propagation.transmission import check_entries
        try:
            check_entries(load_library(self["library_version"]), self["pass3.transmit_entries"])
        except (OSError, TypeError, ValueError) as e:
            return [about(f"Transmission through glass: {e}. Take {either(fields.in_words(fields.BY_PATH['pass3.transmit_entries']))}.", "pass3.transmit_entries")]
        return []

    # -------------------------------------------------------------------------------------------- the times of a moving run
    def _times(self) -> list[str]:
        """The rules between the times of a moving run."""
        start, stop, given = self["window.start_ms"], self["window.stop_ms"], self.fields.get("window") or {}
        if "start_ms" not in given or "stop_ms" not in given or stop <= start:
            return [about("Simulated time: give its start and its end, the end after the start.", "window.start_ms", "window.stop_ms")]
        bad = [about(f"{label(a)}: {self[a]} ms is not a multiple of the {self[b]} ms {BETWEEN[b]}. Take {_around(self[a], self[b])} ms.", a, b)
               for a, b in MULTIPLES if self[a] % self[b]]
        bad += self._window_fits(start, stop - start) + self._step_fits()
        if self["launch_max"] > 1 and not self["vary_seed"]:
            bad.append(about(f"Repeating a launch finds nothing new while all launches send the same rays: switch on “{label('vary_seed')}”, or launch once at a time.",
                             "launch_max", "vary_seed"))
        return bad

    def _window_fits(self, start: int, length: int) -> list[str]:
        """The simulated time is cut into launches from its start on, and previews are counted from time 0."""
        launch, preview = self["discovery_ms"], self["preview_ms"]
        near = self._launches_near(start, length)
        others = f"{either(near)} ms, or " if near else ""
        if length % launch:
            longer = max((length + launch // 2) // launch, 1) * launch
            return [about(f"The simulated time ({_seconds(length)}) must be a multiple of the {launch} ms between launches: take {others}{_seconds(longer)}.",
                          "discovery_ms", "window.stop_ms")]
        if start % preview:
            base, then = ("discovery_ms", others + "start at") if start % launch else ("preview_ms", "start at")
            return [about(f"The start of the simulated time ({_seconds(start)}) must be a multiple of the {self[base]} ms {BETWEEN[base]}: "
                          f"{'take ' if then != 'start at' else ''}{then} {either([_seconds(x) for x in (start // preview * preview, (start // preview + 1) * preview)])}.",
                          "window.start_ms", base)]
        return []

    def _launches_near(self, start: int, length: int) -> list[int]:
        """The times between launches next to the job's, below and above, that divide the simulated time, its start and what is usual between
        everything that follows the launches; only those within a factor of two."""
        launch, whole = self["discovery_ms"], math.gcd(start, length, *(fields.default(name) for name, _ in MULTIPLES))
        return [x for x in _next_to(launch, _divisors(whole)) if launch <= 2 * x and x <= 2 * launch]

    def _step_fits(self) -> list[str]:
        step_us, launch_us = 1000 * self["solve_ms"], 1000 * self["discovery_ms"]
        if abs(step_us - round(step_us)) < 1e-6 and launch_us % round(step_us) == 0:
            return []
        least = 1000 * fields.BY_PATH["solve_ms"]["min"]
        near = [f"{x / 1000:g}" for x in _next_to(step_us, [d for d in _divisors(launch_us) if d >= least])]
        return [about(f"The time step ({self['solve_ms']:g} ms) must divide the {self['discovery_ms']} ms between launches: take {either(near)} ms.", "solve_ms", "discovery_ms")]

    def _users(self) -> list[str]:
        """The users of a still run."""
        points, probes = self["points"], self["probes"]
        if points is None and not probes:
            return [about("Say where the users stand: take them from a file, or place at least one by hand.", "probes", "points")]
        if points is not None and probes:
            return [about("The users come from a file and are placed by hand as well: keep one of the two.", "probes", "points")]
        if points is not None and not (points and all(_is_position(p) or _is_indoors(p) for p in points)):
            return [about('Users placed by hand: give at least one, each with its position [x, y, z] in metres, or inside a building as {"building": its name, "floor": 1 for the '
                          'ground floor, "at": [x, y]}.', "points")]
        if self["part"] is not None and not (len(self["part"]) == 2 and all(isinstance(x, int) for x in self["part"]) and 0 <= self["part"][0] < self["part"][1]):
            return [about("Part of the users: write [k, n] for every n-th user from the k-th on, with k from 0 to n - 1.", "part")]
        return []

    def _files(self) -> list[str]:
        """What the site must hold for this job. A job on a scene.file needs no site."""
        bad = self._scene_files() or self._modifiers() or self._buildings()
        if self["scene.file"] and not bad:
            return self._places()
        world = self["world.id"] if self.moving and self["world.kind"] == "generated" else None
        for what, field, path in ((f"World: {world}", "world.id", f"channels/{self.site()}/worlds/{world}/data/traj.npz" if world else None),
                                  ("Users file", "probes", self["probes"]), ("Stations file", "stations_file", self["stations_file"])):
            if path and not (self.root / path).exists():
                bad.append(about(f"{what} does not exist at this site. Choose another, or make it first ({self.root / path}).", field))
        if self.moving and self["world.kind"] == "generated" and not world:
            bad.append(about("World: choose one; it says who moves where.", "world.id"))
        return bad or (self._world_fits(world) if world else []) + self._places() + self._indoors(world)

    def _buildings(self) -> list[str]:
        """The buildings that the job names, and whether there are any."""
        if self["buildings"] is None:
            return []
        try:
            houses = self.houses()
        except ValueError as e:
            return [about(f"Walls of single buildings: {e}.", "buildings.walls")]
        if not len(houses):
            return [about("Buildings: this scene has no outlines of its buildings (site.json), so none can hold users.", "buildings")]
        low, high = 0.5e9, 100e9
        return [] if low <= self["system.carrier_hz"] <= high else [about("Carrier: the loss of walls is known from 0.5 to 100 GHz only.", "system.carrier_hz", "buildings")]

    def _indoors(self, world: str | None) -> list[str]:
        """Users in a building that lets no waves in would find no path at all. And floors must lie where the world has them."""
        agents = json.loads((self.root / f"channels/{self.site()}/worlds/{world}/data/agents.json").read_text(encoding="utf-8")) if world else {}
        if self["buildings"] is not None:
            made, storey = agents.get("storey_m"), self["buildings.storey_m"]
            return [about(f"Height of a storey: the world {world} was made with {made:g} m, not {storey:g} m. Take {made:g} m, or make the world again.", "buildings.storey_m", "world.id")] if made not in (None, storey) else []
        if world:
            inside = sorted({agents["agents"][u["agent_id"]].get("building") for u in agents["ues"] if self["ues"] is None or u["id"] in self["ues"]} - {None})
        elif self["probes"]:
            users = json.loads((self.root / self["probes"]).read_text(encoding="utf-8"))["probes"]
            inside = sorted({p.get("building") for p in users} - {None})
        else:
            return []
        return [about(f"Users are inside {either(inside)}, but the job lets no waves into buildings. {OPEN_THEM}", "buildings")] if inside else []

    def _world_fits(self, world: str) -> list[str]:
        """A world was made around the walls of one version of the scene."""
        made = json.loads((self.root / f"channels/{self.site()}/worlds/{world}/data/agents.json").read_text(encoding="utf-8")).get("scene_version")
        return [] if made == self["scene.version"] else [about(f"World: {world} was made for version {made} of the scene, not for {self['scene.version']}. Choose another world, or "
                                                               "make it again for this scene.", "world.id", "scene.version")]

    def _scene_files(self) -> list[str]:
        file, version = self["scene.file"], self["scene.version"]
        if file and version:
            return [about("Two scenes are named, a version of the site's and a file: keep one of the two.", "scene.version", "scene.file")]
        if file:
            own = {f.stem for f in SIONNA_SCENES.glob("*/*.xml")}
            return [] if file in own or Path(file).exists() else [about(f"Scene file: {file} is neither a file nor a scene of Sionna. Take one of {', '.join(sorted(own))}.", "scene.file")]
        if not version:
            return [about("Version of the scene: say which one of the site's scenes to use.", "scene.version")]
        xml = self.scene_xml()
        return self._materials(xml) if xml.exists() else [about(f"The scene {version} does not exist at this site with this mesh detail, street furniture and variant of the meshes. "
                                                                f"Choose others, or export it first ({xml}).", "scene.version", "scene.detail", "scene.clutter", "scene.rt_dir")]

    def _estimated(self, used: set, carrier: float, entries: dict) -> str:
        """What of these materials is not measured near the carrier, by the band of the library that is nearest; "" up to 10 GHz, where it is little."""
        from sionna.rt.sim.propagation.materials import evidence, scattering_at
        known = evidence(self["library_version"])
        if not known or carrier <= 10:
            return ""
        band = min(known["bands"], key=lambda b: abs(math.log(b["carrier_hz"] / 1e9 / carrier)))["id"]
        changed, rows = self["material_overrides"] or {}, {k: known["entries"][k][band] for k in sorted(used) if k in known["entries"]}
        values = [k for k, r in rows.items() if r["kind"] == "estimated" and "model" not in changed.get(k, {})]
        scatter = [k for k, r in rows.items() if r["scattering"]["kind"] != "measured" and scattering_at(entries[k], carrier).get("S") and not {"scattering", "scattering_at"} & set(changed.get(k, {}))]
        parts = [f"{len(values)} of {len(rows)} materials are estimates"] * bool(values)
        parts += [f"the scattering of {len(scatter)} is assumed, not measured"] * bool(scatter and self.trace(2))
        return " and ".join(parts)

    def _modifiers(self) -> list[str]:
        """What stops the tree crowns, or anything else that weakens paths, from being set up."""
        from sionna.rt.sim.propagation import make_modifiers
        try:
            make_modifiers(self)
        except (OSError, ValueError) as e:
            text = str(e)
            for path in (path for path in fields.BY_PATH if path.startswith("foliage.")):
                text = text.replace(path, f"“{label(path)}”")
            return [about(f"Tree crowns: {text}.", "foliage")]
        return []

    def scene_xml(self) -> Path:
        """The file of the scene this job uses."""
        from sionna.rt.sim.world.scene import scene_file
        if self["scene.file"]:
            own = SIONNA_SCENES / self["scene.file"] / f"{self['scene.file']}.xml"
            return own if own.exists() else Path(self["scene.file"])
        return scene_file(self.fields["scene"], self.site(), self.root)

    def _used_materials(self, xml: Path) -> set:
        """The entries of the library that the scene and the bodies that may move in it are made of."""
        import re
        used = set(re.findall(r"placeholder-(\w+)", xml.read_text(encoding="utf-8", errors="replace")))
        return used | (_body_materials() if self.moving and self["world.kind"] == "generated" else set())

    def _materials(self, xml: Path) -> list[str]:
        """Materials of the scene and of the moving bodies that the library lacks."""
        from sionna.rt.sim.propagation.materials import load_library
        try:
            entries = load_library(self["library_version"])["entries"]
        except (OSError, TypeError, ValueError) as e:
            return [about(f"Material library: version {self['library_version']} cannot be read ({e}). Take another one.", "library_version")]
        used = self._used_materials(xml)
        bad = self._overrides(entries)
        bad += [about(f"Material library: version {self['library_version']} does not have {k}, which the scene uses. Take another version, or add the material.", "library_version")
                for k in sorted(used - set(entries))]
        return bad

    def _borrowed(self) -> list[str]:
        """Materials of the scene and the bodies whose values at the job's carrier are those of another frequency, because nothing is known for it."""
        from sionna.rt.sim.propagation.materials import known_at, load_library
        carrier, from_, notes = self["system.carrier_hz"] / 1e9, {}, []
        if self["foliage"] and self["foliage.db_per_m"] is None:
            from sionna.rt.sim.propagation.foliage import BAND_HZ
            low, high = BAND_HZ[self["foliage.season"]]
            if not low <= self["system.carrier_hz"] <= high:
                notes = [about(f"Tree crowns: their loss was measured from {low / 1e9:g} to {high / 1e9:g} GHz, and that is used at {carrier:g} GHz as well. Give a value of your own if you have one.",
                               "foliage.db_per_m", "system.carrier_hz")]
        if self["scene.file"]:
            return notes
        try:
            library = load_library(self["library_version"], overrides=self["material_overrides"])
            used = self._used_materials(self.scene_xml()) & set(library["entries"])
        except (OSError, TypeError, ValueError, site.SiteError):                                    # mistakes() says what is wrong
            return notes
        used = {k for k in used if not library["entries"][k].get("absorber")}
        for k in sorted(used):
            if (near := known_at(library, k, carrier)) != carrier:
                from_.setdefault(f"{near:.3g}", []).append(k)
        if not from_:
            rough = self._estimated(used, carrier, library["entries"])
            return ([about(f"Carrier: at {carrier:g} GHz {rough}. Compare settings with such a run, and do not take its levels as those of a real place.", "system.carrier_hz")] if rough else []) + notes
        listed = "; ".join(f"{', '.join(names)}: as at {near} GHz" for near, names in sorted(from_.items(), key=lambda x: float(x[0])))
        return [about(f"Carrier: {sum(map(len, from_.values()))} of {len(used)} materials have no data for {carrier:g} GHz and keep those of the nearest frequency ({listed}).", "system.carrier_hz"), *notes]

    def _overrides(self, entries: dict) -> list[str]:
        """Materials given anew must be in the library, by properties that it knows: others would change nothing, and nobody would notice."""
        from sionna.rt.sim.propagation.materials import entry_law, known_at, load_library
        properties, bad = {k for e in entries.values() for k in e}, []
        for name, values in (self["material_overrides"] or {}).items():
            unknown = [name] if name not in entries else [k for k in values if k not in properties] if isinstance(values, dict) else [str(values)]
            if unknown:
                there = sorted(entries) if name not in entries else sorted(properties)
                bad.append(about(f"Changed materials: {'the library has no' if name not in entries else f'{name} has no property'} {either(unknown)}. Take {either(there)}.", "material_overrides"))
                continue
            try:
                library, ghz = load_library(self["library_version"], overrides={name: values}), self["system.carrier_hz"] / 1e9
                entry = library["entries"][name]
                layers = entry["model"].get("layers")                                     # finding their sheet takes seconds, which a page does not have
                numbers = [known_at(library, name, ghz), *(d for _, d in layers)] if layers else entry_law(library, name, ghz)[1:]
                if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in numbers):
                    raise ValueError("a value is not a number")
                scatter = (entry.get("scattering", {}), *entry.get("scattering_at", {}).values())
                if not all(isinstance(s, dict) for s in scatter):
                    raise ValueError("scattering needs its S, pattern and so on by name")
                if not layers and not (numbers[0] >= 1 and numbers[1] >= 0 and numbers[2] > 0):
                    raise ValueError("the permittivity is at least 1, the conductivity not negative, and the thickness above 0")
                if not all(0 <= s.get(k, 0) <= 1 for s in scatter for k in ("S", "K_x")):
                    raise ValueError("S and K_x lie between 0 and 1")
            except (AttributeError, IndexError, KeyError, TypeError, ValueError) as e:
                bad.append(about(f"Changed materials: the values of {name} cannot be used ({type(e).__name__}: {e}). Write them as the library does.", "material_overrides"))
        return bad

    def _places(self) -> list[str]:
        """Stations and hand-placed users where none can stand."""
        try:
            stations = self.stations()
        except JobError as e:
            return [about(str(e), "stations")]
        bad = _names_of_stations([s["name"] for s in stations] + list(dict.fromkeys(s["site"] for s in stations if "site" in s))) + [
            about(f"Station {s['name']}: give its place as [x, y, z] in metres.", "stations") for s in stations if not _is_position(s["position"])]
        if bad:
            return bad
        try:
            houses, points = self.houses(), []
            for k, p in enumerate(self["points"] or []):
                points.append(_point(p, houses))
        except ValueError as e:
            return [about(f"User {k} placed by hand: {e}.", "points", "buildings")]
        placed = [(f"Station {s['name']}", s["position"], "stations") for s in stations] + [(f"User {k} placed by hand", p, "points") for k, p in enumerate(points)]
        placed += [(f"The {end} of track {k}", t[end], "world") for k, t in enumerate((self.fields.get("world") or {}).get("tracks") or []) for end in ("start", "end") if _is_position(t.get(end))]
        at = lambda p: ", ".join(f"{float(x):.2f}".rstrip("0").rstrip(".") for x in p)
        ground = self._ground() if any(p[2] < 0 for _, p, _ in placed) else 0.0
        bad = [about(f"{what} at {at(p)} m lies below the ground, which is at {ground:g} m: raise it.", field) for what, p, field in placed if p[2] < min(ground, 0)]
        boxes = [] if self["scene.file"] else site.site_footprints(self["scene.version"], self.root, self.site())["wings"]
        return bad + [about(f"{what} at {at(p)} m stands inside the building {name}: move it, or raise it above {b[4]:g} m." + ("" if field == "stations" else f" {OPEN_THEM}"), field)
                      for what, p, field in placed if houses is None or field == "stations"
                      for name, _, parts in boxes for b in parts if b[0] < p[0] < b[1] and b[2] < p[1] < b[3] and 0 <= p[2] < b[4]]

    def _ground(self) -> float:
        """Height of the ground in metres: 0 at a site. Of another scene only its lowest point is known."""
        from sionna.rt.sim.world.mesh import lowest_point
        return lowest_point(self.scene_xml()) if self["scene.file"] else 0.0


# ------------------------------------------------------------------------------------------------ helpers
def _names_of_stations(names: list) -> list[str]:
    """What is wrong with the names of the stations: files are named after them, also on systems that take N and n for one name."""
    if not names:
        return [about("Stations: this scene has none of its own. Add at least one, with its place, azimuth and downtilt.", "stations")]
    bad = [about(f"Station {n}: files are named after it, so use letters, digits, - _ and dots within the name.", "stations") for n in names if not is_file_name(n)]
    alike = {str(n).casefold(): [m for m in names if str(m).casefold() == str(n).casefold()] for n in names}
    return bad + [about(f"The stations {' and '.join(map(str, same))} have the same name" + (", but for upper and lower case" if len(set(same)) > 1 else "") + ": give one of them another.",
                        "stations") for same in alike.values() if len(same) > 1]


def _next_multiple(value: int, step: int, of_start: int = 0) -> int:
    """The smallest multiple of `step` from `value` on; of those up to twice as long rather one that the start is a multiple of, if there is one."""
    first = max(-(-value // step), 0) * step
    return next((x for x in range(first, 2 * first + 1, step) if x and of_start % x == 0), first)


def _divisors(n: int) -> list[int]:
    return sorted({x for k in range(1, math.isqrt(n) + 1) if n % k == 0 for x in (k, n // k)})


def _next_to(value: float, allowed: list) -> list:
    """The allowed values next to one that is not among them: the nearest below and the nearest above, where there are."""
    return [x for x in allowed if x < value][-1:] + [x for x in allowed if x > value][:1]


def _around(value: int, step: int) -> str:
    """The multiples of `step` next to a value."""
    return either([x for x in (value // step * step, (value // step + 1) * step) if x])


def _seconds(ms: int) -> str:
    """A time in ms as the page shows it: 0 s, 1.0 s, 1.001 s."""
    return f"{ms / 1000:.1f} s" if ms and ms % 100 == 0 else f"{ms / 1000:g} s"


def _body_materials() -> set:
    """Materials of the bodies a generated world may hold."""
    from sionna.rt.sim.world.generated import assets_folder
    assets = json.loads((assets_folder() / "assets.json").read_text(encoding="utf-8"))["assets"]
    return {p["material"] for a in assets.values() for p in a["parts"]}


def _production(name: str, scene: dict) -> dict:
    library = {} if scene.get("file") else {"library_version": fields.default("library_version")}
    return {"name": name, "note": "", "scene": scene, **library, "sionna_rt": fields.default("sionna_rt"), "system": fields.defaults("system")}


def _passes(scene: dict) -> dict:
    """The passes of a new job. Sionna's own materials do not scatter, so a job on a scene.file has no diffuse pass."""
    diffuse = {} if scene.get("file") else {"pass2": fields.defaults("pass2")}
    return {"pass1": fields.defaults("pass1"), **diffuse, "guard": {"batch": fields.default("guard.batch")}}


def _station(b: dict, turned: bool = False) -> dict:
    """A station record with its angles in both forms; turned: the degrees are what counts, not a stored orientation."""
    if turned or "orientation" not in b:
        turn = [math.radians(b["azimuth_deg"]), math.radians(b["downtilt_deg"]), 0.0]
    else:
        turn = [float(x) for x in b["orientation"]]
    position = np.asarray(b["position"]).tolist()
    return {"name": b["name"], "position": position, "orientation": turn, "azimuth_deg": math.degrees(turn[0]), "downtilt_deg": math.degrees(turn[1]),
            **({"sectors": b["sectors"]} if b.get("sectors") is not None else {})}


def _sectors(station: dict) -> list[dict]:
    """A station record as one for each of its sectors. They stand at one point, so the same paths lead to all of them."""
    count = station.pop("sectors", 1)
    if type(count) is not int or count not in SECTORS:
        raise JobError(f"Station {station['name']}: sectors must be {either(SECTORS)}, not {count!r}.")
    if count == 1:
        return [station]
    yaw, *rest = station["orientation"]
    turns = [math.remainder(yaw + 2 * math.pi * k / count, 2 * math.pi) for k in range(count)]
    return [{**station, "name": f"{station['name']}-{k + 1}", "orientation": [turn, *rest], "azimuth_deg": math.degrees(turn), "site": station["name"], "sector": k + 1}
            for k, turn in enumerate(turns)]


def _is_indoors(p) -> bool:
    """A user placed by building and floor."""
    return (isinstance(p, dict) and {"building", "floor", "at"} <= set(p) <= {"building", "floor", "at", "height_m"} and isinstance(p["building"], str)
            and type(p["floor"]) is int and _is_position([*p["at"], p.get("height_m", 0)] if isinstance(p["at"], list) else None))


def _point(p, houses) -> list[float]:
    """The position of a user placed by hand. houses: where one may be placed by building and floor; ValueError if there is no such place."""
    if not isinstance(p, dict):
        return [float(x) for x in p]
    if houses is None:
        raise ValueError(f"the job lets no waves into buildings. {OPEN_THEM[:-1]}")
    return houses.place(p["building"], p["floor"], p["at"], p.get("height_m", 1.5))


def _is_position(p) -> bool:
    return isinstance(p, (list, tuple)) and len(p) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in p)
