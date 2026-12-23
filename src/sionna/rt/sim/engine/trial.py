"""Trying one instant of a job in a few seconds: a process that keeps the scene loaded and answers one request after the
other (doc/source/simulation/developing.md).

A trial of a still job is a still run of the links that are asked for. One of a moving job (Instant) finds and solves its
paths as the moving run would at that time, and keeps them in the format of a still run. Pass 1 is launched twice, with
different rays: what the second launch still adds is the measure of what one launch misses (`missing_share`).
"""
from __future__ import annotations

import contextlib
import json
import queue
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from ..data.jobspec import Job, JobError
from ..data.rawpaths import RawPaths
from ..world.world import load_world
from .chains import ChainPool, chains_of, each_chain_once, launched_chains
from .crew import carry_out
from .from_users import Turns
from .memory import CardFull, is_short, shortage
from .monitor import share_per_link
from .passes import TracePass
from .records import now
from .solve import solve_chains
from .stage import Stage, Users, houses_with_users
from .still import StillRun
from .stopwatch import Stopwatch

MOST_RAYS = 256_000_000
IDLE_S = 600                          # without a request for so long the process ends and frees the card
KEEP = 10                             # folders of the latest answers that stay on the disk
# Fields that do not change what is loaded: another trial with other values of these uses the same scene
NOT_THE_SCENE = {"name", "note", "window", "pass1", "pass2", "pass3", "guard", "discovery_ms", "solve_ms", "lookahead_ms",
                 "diffuse_discovery_ms", "keep_ms", "block_ms", "preview_ms", "vary_seed", "launch_max", "launch_new_share", "user_launches",
                 "miss_alarm", "checkpoint_s", "progress_s", "server_alias"}


class RequestError(ValueError):
    """A request that cannot be answered as it is put."""


class Instant(StillRun):
    """One instant of a moving scene."""

    def _launch(self, trace: TracePass, station: dict, links: list[dict]) -> RawPaths:
        """Pass 2: the launch itself. The others: the chains that two launches find, solved at the instant. Between the two lie, in the
        first pass, those from the users, and where bodies shade one without the bodies, as every second one of a run is."""
        self.stage.pose(self.t_ms)
        if trace.number == 2:
            return super()._launch(trace, station, links)
        pool, launches, batches = ChainPool(trace.trace.max_depth), [], []
        users, launcher = Users(*(np.array([l[k] for l in links]) for k in ("ue", "position", "velocity"))), self.launchers[trace.number]
        for again, bodies in enumerate((True, False, True) if self.stage.shades else (True, True)):
            if bodies and again and trace.number == 1 and "users" in self.launchers:
                self.stage.pose(self.t_ms)
                launches += self._from_users(trace, station, links, users, pool)
            self.stage.pose(self.t_ms, bodies=bodies)
            found, records = launched_chains(self.stage, launcher, trace, station, users, trace.trace.seed + again)
            launches.append(pool.add(found, again))
            batches += records
        nothing = np.zeros(0, np.int64)
        here = [s["name"] == station["name"] for s in self.stage.stations]
        solution = solve_chains(self.stage, trace, [pool.table()] * len(here),
                                [np.arange(len(pool)) if h else nothing for h in here], self.t_ms, points=True)[here.index(True)]
        out = _as_raw(solution, pool.table(), users.ids, launcher.about(
            station["position"], trace.orientation(station), users.position, users.velocity, tx_ports=trace.ports, tx_name=station["name"]))
        power = (np.abs(solution["a"]) ** 2).sum((1, 2))
        known = np.isin(solution["chain"], np.concatenate(launches[:-1]))
        added = share_per_link(pool.table()["ue"][solution["chain"]], power, ~known)
        out.meta.update(batches=batches, last_added=[added.get(int(u), 0.0) for u in users.ids])
        return out

    def _from_users(self, trace: TracePass, station: dict, links: list[dict], users: Users, pool: ChainPool) -> list[np.ndarray]:
        """Launches from the users into the pool: the rows that each round found."""
        turns, rows = Turns(self.job["user_launches"], self.job["launch_new_share"]), []
        by_row = Users(np.arange(len(users)), users.position, users.velocity)
        for number in range(turns.most):
            whose = turns.next(by_row.ids, number)
            parts = [chains_of(paths, users) for paths in self._seen_by_users(trace, station, links, by_row, whose, number)] if whose else []
            if not parts:
                break
            found, before = each_chain_once({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, self.stage), len(pool)
            rows.append(pool.add(found, -1 - number))
            gave = share_per_link(found["ue"], found["power"], rows[-1] >= before)
            for row in whose:
                turns.launched(row, number, gave.get(int(users.ids[row]), 0.0))
        return rows

    def _weaken(self, trace: TracePass, raw: RawPaths, station: dict, links: list[dict]) -> None:
        if trace.number == 2:                                                # solved chains are weakened already
            super()._weaken(trace, raw, station, links)


def _as_raw(solution: dict, table: dict, ue: np.ndarray, meta: dict) -> RawPaths:
    """A solution as the paths of the users `ue`, one row each, padded to the longest."""
    chain = solution["chain"]
    row = np.argsort(ue)[np.searchsorted(np.sort(ue), table["ue"][chain])]
    order = np.argsort(row, kind="stable")
    row, count = row[order], np.bincount(row, minlength=len(ue))
    slot = np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count)
    n, most, depth = len(ue), int(count.max(initial=0)), table["types"].shape[1]

    def padded(values: np.ndarray, empty=0) -> np.ndarray:
        out = np.full((n, most, *values.shape[1:]), empty, values.dtype)
        out[row, slot] = values[order]
        return out
    valid = np.zeros((n, most), bool)
    valid[row, slot] = True
    single = lambda name: padded(solution[name].astype(np.float32))
    return RawPaths(np.moveaxis(padded(solution["a"]), 1, -1), single("tau"), single("k_t"), single("k_r"), single("fd"),
                    padded(table["types"][chain]), valid, dict(meta), padded(table["prims"][chain], -1),
                    padded(table["objects"][chain], -1), single("points").reshape(n, most, depth, 3))


class Trials:
    """Answers requests, and keeps the scene of the last one."""

    def __init__(self, folder: Path):
        self.folder, self.count = folder, 0
        self._scene, self._stage = None, None
        self._compiled: set = set()                                         # what this process has traced: (moving, pass, its switches)

    def answer(self, request: dict, say=lambda stage: None) -> dict:
        """One request; whatever goes wrong is said in the answer. say(stage) is called with what is done now, in words."""
        start = time.time()
        try:
            return {"id": request.get("id"), "ok": True, **self._run(request, say), "seconds": round(time.time() - start, 2)}
        except (RequestError, JobError, CardFull, SystemExit) as error:
            return {"id": request.get("id"), "ok": False, "error": str(error)}
        except Exception as error:                                                   # noqa: BLE001 (the process goes on)
            traceback.print_exc()
            told = shortage("This trial") if is_short(error) else f"{type(error).__name__}: {error}"
            return {"id": request.get("id"), "ok": False, "error": str(told)}

    def _run(self, request: dict, say) -> dict:
        job, t_ms, rays, warnings = self._job(request), request.get("t_ms") or 0, request.get("rays"), []
        if isinstance(rays, bool) or not isinstance(rays, (int, float)) or not 1 <= rays <= MOST_RAYS:
            raise RequestError(f"rays must be a number from 1 to {MOST_RAYS}")
        job = _with_rays(job, int(rays))
        stage = self._stage_of(job, t_ms, say)
        links = self._links(job, stage, t_ms, request.get("links") or [])
        self.count += 1
        out = self.folder / f"trial_{self.count:05d}"
        out.mkdir(parents=True)
        run = (Instant if job.moving else StillRun)(job, stage, out, Stopwatch(), warnings.append, links, t_ms)
        with run.pen:
            run.begin()
            for number, step in enumerate(run.steps, 1):
                say(f"{self._first_time(run)}tracing from station {stage.stations[step.station]['name']} ({number} of {len(run.steps)})")
                carry_out(run, step)
            run.finish({"seconds_total": None, "seconds": dict(run.watch.seconds), "gpu_peak_mib": None, "sessions": 1, "cards": 1, "created": now()})
        for old in sorted(self.folder.glob("trial_*"))[:-KEEP]:
            shutil.rmtree(old, ignore_errors=True)
        added = [v for notes in run.launched.values() for v in notes.get("pass1_last_added", [])]
        return {"run": str(out), "missing_share": max(added, default=None), "warnings": warnings}

    def _first_time(self, run: StillRun) -> str:
        """What to say before a trace that needs programs which this process has not used yet; they are compiled while it runs. A
        mechanism that is switched on or off makes another program."""
        switches = lambda trace: tuple(v for v in trace.to_dict().values() if isinstance(v, bool))
        needs = {(run.job.moving, p.number, switches(p.trace)) for p in run.passes}
        new, self._compiled = needs - self._compiled, self._compiled | needs
        return "compiling for the first time, then " if new else ""

    @staticmethod
    def _job(request: dict) -> Job:
        if not isinstance(request.get("job"), dict):
            raise RequestError("a request needs a job, as an object")
        job = Job(request["job"])
        job.check()
        return job

    def _stage_of(self, job: Job, t_ms, say) -> Stage:
        """The scene of a job with the buildings that its users are in at t_ms or within its window; the one that is loaded, if it is the same."""
        held = houses_with_users(job, load_world(job["world"]) if job.moving else None, t_ms if job.moving else None) if job["buildings"] is not None else None
        scene = json.dumps([{k: v for k, v in job.fields.items() if k not in NOT_THE_SCENE}, held and [h.name for h in held.houses]], sort_keys=True)
        if scene != self._scene:
            say("loading the scene")
            self._scene, self._stage = None, None                           # the old one goes before the new one comes
            self._stage = Stage.of_job(job, t_ms if job.moving else None)
            self._scene = scene
        return self._stage

    @staticmethod
    def _links(job: Job, stage: Stage, t_ms, wanted: list) -> list[dict]:
        """The links [station, user] that are asked for, where they are at t_ms. A user of a moving scene is named by its id
        in the world, one of a still scene by its place among the users of the job, which `describe` lists."""
        if not job.moving:
            links = job.links()
            place = {ue: k for k, ue in enumerate(dict.fromkeys(l["ue"] for l in links))}
            known = {(l["station"], place[l["ue"]]): {**l, "ue": place[l["ue"]]} for l in links}
        else:
            ids, position, velocity, orientation = stage.world.ue_state(t_ms)
            users = [(int(u), p, v, o) for u, p, v, o in zip(ids, position, velocity, orientation) if int(u) in stage.ue_ids]
            known = {(s["name"], u): {"station": s["name"], "ue": u, "position": p.tolist(),
                                      "velocity": v.tolist(), "ue_orientation": o.tolist()}
                     for s in stage.stations for u, p, v, o in users}
            for number, link in enumerate(known.values()):
                link["id"] = number
        chosen = [tuple(w) for w in wanted]
        unknown = [w for w in chosen if w not in known]
        if unknown or not chosen:
            raise RequestError("; ".join(f"there is no user {u} at {t_ms} ms for a station {s}" for s, u in unknown)
                               or "links must name at least one [station, user]")
        return [known[w] for w in dict.fromkeys(chosen)]


def _with_rays(job: Job, rays: int) -> Job:
    """The job with this many rays in the first pass, which is launched twice, and with no more in the others."""
    first = {"samples_per_src": rays, "seeds": [job["pass1.seed"], job["pass1.seed"] + 1]} if job.fields.get("pass1") else {}
    fewer = {name: {"samples_per_src": min(rays, job[f"{name}.samples_per_src"])} for name in ("pass2", "pass3") if job.fields.get(name)}
    changed = {**({"pass1": first} if first else {}), **fewer}
    return Job({**job.fields, **{name: {**job.fields[name], **values} for name, values in changed.items()}}, job._root)


def serve(source=None, sink=None, idle_s: float = IDLE_S) -> None:
    """Reads one request per line and answers with one line each, until the input ends or nothing comes for idle_s. Lines with a "stage"
    before the answer say what is done now."""
    source, sink = source or sys.stdin, sink or sys.stdout
    with contextlib.redirect_stdout(sys.stderr):                            # whatever else prints does not disturb the answers
        _serve(source, sink, idle_s)


def _serve(source, sink, idle_s: float) -> None:
    lines: queue.Queue = queue.Queue()

    def read():
        for line in source:
            lines.put(line)
        lines.put(None)
    threading.Thread(target=read, daemon=True).start()
    with tempfile.TemporaryDirectory(prefix="sionna_trials_") as folder:
        trials = Trials(Path(folder))
        while True:
            try:
                line = lines.get(timeout=idle_s)
            except queue.Empty:
                return
            if line is None:
                return
            if line.strip():
                print(json.dumps(_answer(trials, line, sink)), file=sink, flush=True)


def _answer(trials: Trials, line: str, sink) -> dict:
    try:
        request = json.loads(line)
    except ValueError as error:
        return {"id": None, "ok": False, "error": f"not a JSON object: {error}"}
    if not isinstance(request, dict):
        return {"id": None, "ok": False, "error": "not a JSON object"}
    return trials.answer(request, lambda stage: print(json.dumps({"id": request.get("id"), "stage": stage}), file=sink, flush=True))
