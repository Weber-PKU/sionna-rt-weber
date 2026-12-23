"""A run of a still scene: the paths of every link at one instant.

Nothing moves, so what a launch finds is already solved for the only instant there is. A run is a list of steps, one per
station: launch every pass to the users of the station, keep the paths, put the antennas on and compute the figures of
every link. With several seeds in a pass, its launches are united, each path once; what the last of them still added
tells how much one launch may miss.
"""
from __future__ import annotations

import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.exportspec import rbg_centres
from ..data.files import write_json, write_whole
from ..data.formats import STILL
from ..data.jobspec import Job
from ..data.rawpaths import RawPaths
from ..data.site import code_version, engine_version
from . import records
from .background import Pen
from .checkpoint import Checkpoint
from .from_users import SEED, Turns, chains_from, launcher_for_users, solved_from
from .launch import Launcher
from .passes import TracePass, passes_of
from .solve import weaken_launched
from .stage import Stage, Users
from .stopwatch import Stopwatch

PANEL_OF_FIGURES = (4, 8)              # the codebook loss among the figures is defined for this panel only


@dataclass(frozen=True)
class Step:
    kind: str                          # always "station"
    station: int


class StillRun:
    unit = "stations"

    def __init__(self, job: Job, stage: Stage, out: Path, watch: Stopwatch, warn, links: list[dict] | None = None, t_ms=0):
        """links: to trace instead of all of the job (Job.links()). t_ms: the instant, for modifiers that change in time."""
        self.t_ms = t_ms
        self.job, self.stage, self.out, self.watch, self.warn = job, stage, out, watch, warn
        system = job.system()
        self.panel, self.ue_antenna = system["panel"], system["ue"]
        self.freqs = rbg_centres(system["num_prb"], system["scs_hz"], system["rbg_size"])
        self.passes = passes_of(job, stage)
        self.launchers = {p.number: stage.scene and Launcher(stage.scene, p.trace, job.guard(), new_rays=bool(job[f"{p.name}.seeds"]),
                                             diffraction_share=job["diffraction_sampling_probability"]) for p in self.passes}
        if job["user_launches"] and 1 in self.launchers:
            self.launchers["users"] = launcher_for_users(job, stage, new_rays=True)
        self._found: dict[tuple, dict] = {}                          # (user, number of its launch) -> chains to the stations that have not taken them yet
        # The users of a trace come in the order of the links, and links.json lists these by id
        links = sorted(job.links() if links is None else links, key=lambda l: l["id"])
        self.links = {s["name"]: [l for l in links if l["station"] == s["name"]] for s in stage.stations}
        self.steps = [Step("station", i) for i, s in enumerate(stage.stations) if self.links[s["name"]]]
        self.total = len(self.steps)
        self.figures: list[dict] = []
        self.channels: dict[str, np.ndarray] = {}                    # station -> H [link, frequency, port]
        self.launched: dict[str, dict] = {}                          # station -> seconds and guard records of its passes
        self.pen = Pen()
        self._saved: set[str] = set()

    def done(self, steps_done: int) -> int:
        return steps_done

    # ------------------------------------------------------------------ one station
    def independent(self, step: Step) -> bool:
        return True

    def changes_chains(self, step: Step) -> bool:
        return False

    def news(self, mark) -> tuple:
        return None, None

    def learn(self, news) -> None:
        pass

    def proceed(self, step: Step):
        """The station of the step (crew.py)."""
        (found, channel, notes, figures), = yield [("station", step.station)]
        name = self.stage.stations[step.station]["name"]
        for trace, raw in zip(self.passes, found):
            self.pen.hand_over(self._write_paths, name, trace, raw)
        self.channels[name] = channel
        self.figures += figures
        self.launched[name] = notes

    def work(self, task: str, number: int) -> tuple:
        """All that a card does for a station: its paths in every pass, the channel of its links, notes on the launches, and the figures of its links."""
        station = self.stage.stations[number]
        links, found, channel, notes = self.links[station["name"]], [], 0, {}
        for trace in self.passes:
            start = time.time()
            with self.watch(f"launch_p{trace.number}"):
                raw = self._paths(trace, station, links)
            with self.watch("synthesis"):
                channel = channel + self._channel(raw, station, links)
            found.append(raw)
            notes[f"{trace.name}_s"] = time.time() - start
            notes.update({f"{trace.name}_{k}": raw.meta[k] for k in ("batches", "transmission", "last_added", "user_launches") if k in raw.meta})
        channel = np.asarray(channel, np.complex64)
        return found, channel, notes, self._figures(found, channel, links)

    def _paths(self, trace: TracePass, station: dict, links: list[dict]) -> RawPaths:
        """The paths of one pass from a station to the users of its links, with stable object ids."""
        raw, left_out = trace.own(self._launch(trace, station, links))
        if left_out:
            raw.meta["transmission"] = left_out
        self._weaken(trace, raw, station, links)
        return self._for_file(raw)

    def _weaken(self, trace: TracePass, raw: RawPaths, station: dict, links: list[dict]) -> None:
        """Applies the modifiers of the stage to the paths of a pass."""
        weaken_launched(raw, self.stage, station, np.array([l["position"] for l in links]), self.t_ms)

    def _launch(self, trace: TracePass, station: dict, links: list[dict]) -> RawPaths:
        """What the launches of this pass find: one per seed from the station, and in the first pass those from the users before the last
        of them. last_added: what that one still found."""
        users = np.array([l["position"] for l in links])
        velocities = np.array([l.get("velocity", (0.0, 0.0, 0.0)) for l in links])
        seeds = self.job[f"{trace.name}.seeds"] or [trace.trace.seed]
        parts = [self._launch_once(trace, station, users, velocities, seed) for seed in seeds]
        *before, last = parts
        raw = last if not before else before[0] if len(before) == 1 else RawPaths.union(before)
        if trace.number == 1 and "users" in self.launchers:
            raw = self._with_users(trace, station, links, Users(np.arange(len(links)), users, velocities), raw)
        if before:
            both = RawPaths.union([raw, last])
            both.meta["last_added"] = _added(raw, both).tolist()
            raw = both
        raw.meta["batches"] = [record for part in parts for record in part.meta["batches"]]
        return raw

    def _launch_once(self, trace: TracePass, station: dict, users: np.ndarray, velocities: np.ndarray, seed: int) -> RawPaths:
        """One launch to all users, room by room (Stage.rooms)."""
        rooms, parts = self.stage.rooms(users, trace.number), []
        for house, rows in rooms:
            self.stage.open_house(house)
            parts.append(self.launchers[trace.number].trace(
                station["position"], trace.orientation(station), users[rows], tx_ports=trace.ports, rx_velocities=velocities[rows],
                tx_name=station["name"], seed=seed, group=house))
        if len(parts) == 1:
            return parts[0]
        order = np.concatenate([rows for _, rows in rooms])
        raw = RawPaths.concat(parts).select(np.argsort(order))
        copies = [p.meta["duplicates_removed"] for p in parts]
        per_user = np.concatenate([c["per_rx"] for c in copies])[np.argsort(order)]
        raw.meta["duplicates_removed"] = {"per_rx": per_user.tolist(), "max_power_share": max(c["max_power_share"] for c in copies)}
        raw.meta["batches"] = [{**record, "rx": rows[record["rx"][0]:record["rx"][1]].tolist(), "building": house} if house >= 0 else record
                               for (house, rows), p in zip(rooms, parts) for record in p.meta["batches"]]
        return raw

    def _with_users(self, trace: TracePass, station: dict, links: list[dict], users: Users, raw: RawPaths) -> RawPaths:
        """These paths, and what launches from the users find besides (from_users.py)."""
        turns, count = Turns(self.job["user_launches"], self.job["launch_new_share"]), 0
        for number in range(turns.most):
            whose = turns.next(users.ids, number)
            if not whose:
                break
            more = [RawPaths.from_sionna(paths) for paths in self._seen_by_users(trace, station, links, users, whose, number)]
            count += len(whose)
            both = RawPaths.union([raw, *more]) if more else raw
            for row, gave in enumerate(_added(raw, both)):
                if row in whose:
                    turns.launched(row, number, gave)
            raw = both
        raw.meta["user_launches"] = count
        return raw

    def _seen_by_users(self, trace: TracePass, station: dict, links: list[dict], users: Users, whose: list[int], number: int):
        """The sionna.rt.Paths from a station that the launches with this number from the users of rows `whose` find, for one room (Stage.rooms) after
        the other. The scene stands as they need it until the next ones are asked for."""
        for house, rows in self.stage.rooms(users.position[whose]):
            self.stage.open_house(house)
            these = [whose[k] for k in rows]
            found = [self._chains_from(trace, links[row], station["name"], number) for row in these]
            user = np.repeat(these, [len(f["ue"]) for f in found])
            if not len(user):
                continue
            chains = {k: np.concatenate([f[k] for f in found]) for k in found[0]}
            paths = solved_from(self.stage, trace, [station], users, chains, np.zeros(len(user), np.int64), user)
            if len(paths.buffer_rows()["rx"]):
                yield paths

    def _chains_from(self, trace: TracePass, link: dict, station: str, number: int) -> dict:
        """The chains from a station to a user that a launch of this user finds. One launch serves all stations that the user has a link
        with; what the others will ask for is kept until they do. The process of one card among several does not see all stations, and launches to the
        one at hand only. The building that the user is in must be open."""
        key = (link["ue"], *link["position"], number)
        if station not in self._found.get(key, {}):
            linked = [s for s in self.stage.stations if (self.out is not None or s["name"] == station) and any((l["ue"], *l["position"]) == key[:-1] for l in self.links[s["name"]])]
            at = np.array([s["position"] for s in linked], float)
            with self.watch("launch_users"):
                found = chains_from(self.launchers["users"], trace, np.asarray(link["position"], float), at, trace.trace.seed + SEED * (link["ue"] + 1) + number)
            self._found[key] = {s["name"]: {k: v[found["ue"] == i] for k, v in found.items()} for i, s in enumerate(linked)}
        chains = self._found[key].pop(station)
        if not self._found[key]:
            del self._found[key]
        return chains

    def _for_file(self, raw: RawPaths) -> RawPaths:
        """The paths with ids that outlive this process, and with what the third pass was allowed."""
        raw.objects = self.stage.ids.stable(raw.objects).astype(np.int32)
        if "transmission" in raw.meta:
            ids = self.stage.ids.stable(raw.meta["transmission"]["allowed_object_ids"])
            raw.meta["transmission"].update(allowed_object_ids=sorted(ids.tolist()),
                                            transmit_entries=list(self.job["pass3.transmit_entries"]))
        return raw

    def _write_paths(self, name: str, trace: TracePass, raw: RawPaths) -> None:
        """raw/<station>_pass<n>: the first and third pass whole; the diffuse pass packed, with the points of its
        strongest paths only."""
        how = {"pack": self.job["pack.pass2"]} if trace.number == 2 else {}
        raw.save(self.out / "raw" / f"{name}_{trace.name}", vertex_top=self.job[f"vertex_top.{trace.name}"], **how)

    def _channel(self, raw: RawPaths, station: dict, links: list[dict]) -> np.ndarray:
        from ..data.synth import synthesize
        h = synthesize(raw, self.panel, np.asarray(station["orientation"]), self.ue_antenna, self.freqs, [0.0],
                       ue_orientations=np.array([l["ue_orientation"] for l in links]))
        return h.cpu().numpy()[:, 0]

    def _figures(self, found: list[RawPaths], channel: np.ndarray, links: list[dict]) -> list[dict]:
        """metrics.json of these links: figures of the propagation, for a V-polarised isotropic station, and of the
        panel's channel, for the first polarisation of station and user."""
        from ..data.metrics import panel_metrics, propagation_metrics, v_port
        seen = [RawPaths(v_port(x.a, x.meta["tx"]["ports"]["polarization"]), x.tau, x.k_t, x.k_r, x.doppler, x.types, x.valid,
                         x.meta, x.prims) for x in found]
        propagation = propagation_metrics(seen[0] if len(seen) == 1 else RawPaths.concat_paths(seen))
        one = channel[:, :, :self.panel.num_rows * self.panel.num_cols]
        if (self.panel.num_rows, self.panel.num_cols) == PANEL_OF_FIGURES:
            panel = panel_metrics(one)
        else:
            power = (np.abs(one) ** 2).mean((1, 2), dtype=np.float64)
            panel = {"panel_power_db": 10 * np.log10(np.where(power > 0, power, np.nan))}                     # null without a path
        about = {"id": "id", "station": "station", "ue": "ue", "road": "road", "los_geom": "los", "class": "class",
                 "d2d_m": "d2d_m", "d3d_m": "d3d_m"}
        return [{**{k: link[name] for k, name in about.items() if name in link},
                 **{k: float(v[i]) if np.ndim(v) else v for k, v in {**propagation, **panel}.items()}}
                for i, link in enumerate(links)]

    # ------------------------------------------------------------------ stopping and going on
    def begin(self) -> None:
        if not self.steps:
            raise SystemExit("nothing to trace: no chosen station has a user")
        records.write_scene(self.job, self.stage, self.out)
        records.write_objects(self.stage, self.out, materials=True)
        self._write_run({"complete": False})

    def save(self, checkpoint: Checkpoint, state: dict) -> None:
        new = {name: h for name, h in self.channels.items() if name not in self._saved}
        self._saved.update(new)
        state = {**state, "figures": list(self.figures), "launched": dict(self.launched)}
        self.pen.hand_over(checkpoint.save, state, {"channels": new})

    def resume(self, checkpoint: Checkpoint, state: dict, parts: list[str]) -> None:
        self.figures, self.launched = state["figures"], state["launched"]
        for part in parts:
            self.channels.update(checkpoint.read(part))
        self._saved = set(self.channels)

    def finish(self, facts: dict) -> None:
        self.pen.finish()
        order = np.argsort([f["id"] for f in self.figures])
        channel = np.concatenate([self.channels[self.stage.stations[s.station]["name"]] for s in self.steps])
        write_whole(self.out / "H.npy", lambda f: np.save(f, channel[order]))
        write_json(self.out / "metrics.json", [self.figures[i] for i in order])
        write_json(self.out / "meta.json", {
            "job": self.job.fields, "code_version": code_version(), "sionna_rt": engine_version(),
            "host": platform.node(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "seconds": facts["seconds_total"], "gpu_peak_mib": facts["gpu_peak_mib"], "materials": self.stage.materials(),
            "per_station": self.launched})
        self._write_run({"complete": True, "seconds": facts["seconds_total"], "stages": facts["seconds"],
                         **{k: facts[k] for k in ("gpu_peak_mib", "sessions", "created", "cards")}})

    def _write_run(self, ending: dict) -> None:
        """run.json, links.json and stations.json: the stations and links that the run holds."""
        used = [self.stage.stations[s.station] for s in self.steps]
        links = sorted((l for s in used for l in self.links[s["name"]]), key=lambda l: l["id"])
        write_json(self.out / "links.json", links)
        records.write_stations(self.job, self.stage, self.passes, self.out)
        write_json(self.out / "run.json", {
            **records.about_run(self.job, self.stage, STILL), "passes": [p.number for p in self.passes],
            "stations": [s["name"] for s in used], "vertex_top": self.job["vertex_top"], "links": len(links), **ending})


def _added(before: RawPaths, after: RawPaths) -> np.ndarray:
    """The share of every user's power that only the second of these has."""
    power = lambda r: np.where(r.valid, r.path_power(), 0).sum(1, dtype=np.float64)
    return 1 - power(before) / np.maximum(power(after), 1e-300)
