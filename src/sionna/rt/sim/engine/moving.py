"""A run of a moving scene: every known path at every instant of a window of time.

Rays are launched every `discovery_ms`; the chains they find join a pool per station and pass. Every `solve_ms` the pool
is solved as the scene then stands, and the solutions are stored in blocks of `block_ms`. Launching runs `lookahead_ms`
ahead of solving: a launch misses paths that live for a moment, and so any launch within that span fills them in
(LESSONS 64). A chain is solved until `keep_ms` after the last discovery that found it. Diffuse chains are too many to
store at every instant: their scatterers are kept, and only a preview is solved, every `preview_ms`.

The work is a list of steps, in an order that depends on the job alone. A checkpoint can lie between any two of them. What a step
needs from a graphics card may be done by other processes, one per card (crew.py); this module alone knows the chains and writes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..data import clock
from ..data.copies import first_of_same
from ..data.devices import C0
from ..data.files import sha256, write_arrays, write_json
from ..data.formats import MOVING, PREVIEW
from ..data.jobspec import Job
from ..data.trackrun import BlockWriter, save_chains
from . import records
from .background import Pen
from .chains import ChainPool, launched_chains
from .checkpoint import Checkpoint
from .diffuse import active_chains, diffuse_chains_of, extra_columns, in_fixed_order, solve_diffuse
from .from_users import PERIOD_MS, SEED, Turns, chains_per_station, launcher_for_users
from .launch import Launcher
from .monitor import Monitor, share_per_link
from .passes import TracePass, passes_of
from .preview import enough_diffuse, strongest
from .solve import PER_PATH, TELLS_APART, solve_chains
from .stage import Stage
from .stopwatch import Stopwatch

NEXT_LAUNCH = 1_000_003                # between the seeds of two launches of one discovery


@dataclass(frozen=True)
class Step:
    """kind: launch, launch diffuse, launch from users, check, solve, preview (a solve with one) or store. at: ms, or for a solve the
    number of the instant (sim/data/clock.py). station: its index, where the step is for one."""
    kind: str
    at: int
    station: int = -1


class MovingRun:
    unit = "ms"

    def __init__(self, job: Job, stage: Stage, out: Path | None, watch: Stopwatch, warn):
        self.job, self.stage, self.out, self.watch, self.warn = job, stage, out, watch, warn
        self.start_ms, self.stop_ms = job["window.start_ms"], job["window.stop_ms"]
        self.solve_us = clock.solve_us({"solve_ms": job["solve_ms"]})
        self.total = self.stop_ms - self.start_ms
        self.passes = passes_of(job, stage)
        self.tracked = [p for p in self.passes if p.number != 2]
        self.diffuse = next((p for p in self.passes if p.number == 2), None)
        batches = {1: job.guard(), 2: replace(job.guard(), batch=job["diffuse_batch"]), 3: job.guard()}
        # The diffuse pass must hit the same scatterers every time. The others look for what the launches before missed
        self.launchers = {p.number: stage.scene and Launcher(stage.scene, p.trace, batches[p.number], new_rays=p.number != 2 and job["vary_seed"],
                                             diffraction_share=job["diffraction_sampling_probability"]) for p in self.passes}
        if job["user_launches"] and 1 in self.launchers:
            self.launchers["users"] = launcher_for_users(job, stage, new_rays=job["vary_seed"])
        self.turns = Turns(job["user_launches"], job["launch_new_share"], max(1, round(PERIOD_MS / job["discovery_ms"])))
        self.links = self._links()
        # Paths are traced without any antenna, so stations at one point, as the sectors of a site, take what one launch finds
        self.together = _at_one_point(stage.stations)
        self.tau_ref = {link["id"]: link["tau_ref_s"] for link in self.links}
        self.steps = self._plan()

        names = [s["name"] for s in stage.stations]
        self.pools = {(s, p.number): ChainPool(p.trace.max_depth) for s in names for p in self.tracked}
        if self.diffuse:
            depth = self.diffuse.trace.max_depth
            self.pools.update({(s, 2): ChainPool(depth, extra_columns(depth)) for s in names})
        self.solved: dict[int, list] = {}      # block start -> [(instant, station, pass, links, solution)], not stored yet
        self.launched: dict[tuple, dict] = {}  # (ms, station, pass) -> what a discovery found, until it is solved
        self.fresh: dict[tuple, np.ndarray] = {}   # (station, pass) -> chains that the latest discovery found first
        self.stored: dict[tuple, dict] = {}    # (ms, station, pass) -> what is stored, and `link` of each path, at discoveries
        self.blocks: dict[str, dict] = {}      # written blocks, as run.json lists them (filled by the pen)
        self.launches, self.user_launches = 0, 0
        self.monitor = Monitor(out and out / "monitor.jsonl")
        self.pen = Pen(waiting=2 * len(names) + 2)
        self._saved = {}                       # how much of every pool and open block the last checkpoint holds

    # ------------------------------------------------------------------ what there is to do
    def _links(self) -> list[dict]:
        """One link per station and user. Its reference delay is that of the straight line where the user first appears."""
        first = {}
        for t in range(self.start_ms, self.stop_ms + 1, self.job["discovery_ms"]):
            users = self.stage.users(t)
            for ue, position in zip(users.ids.tolist(), users.position):
                first.setdefault(ue, position)
        out = []
        for station in self.stage.stations:
            for ue in self.stage.ue_ids.tolist():
                away = None if ue not in first else float(np.linalg.norm(np.asarray(station["position"]) - first[ue]))
                out.append({"id": len(out), "station": station["name"], "ue": ue,
                            "tau_ref_s": None if away is None else away / C0})
        return out

    def _plan(self) -> list[Step]:
        """Every step of the run: discoveries, each followed by the instants that it lets solve."""
        job, stations = self.job, range(len(self.stage.stations))
        instants = iter(range(self.start_ms * 1000 // self.solve_us, self.stop_ms * 1000 // self.solve_us + 1))
        waiting = next(instants)
        steps = []

        def solve_through(t_ms):
            nonlocal waiting
            while waiting is not None and waiting * self.solve_us <= t_ms * 1000:
                at = clock.ms_of(waiting, self.solve_us)
                steps.append(Step("solve" if at % job["preview_ms"] else "preview", waiting))
                following = next(instants, None)
                block = self._block_of(waiting)
                if following is None or self._block_of(following) != block:
                    steps.append(Step("store", block))
                waiting = following

        for t in range(self.start_ms, self.stop_ms + 1, job["discovery_ms"]):
            for s in stations:
                if s in self.together:
                    steps.append(Step("launch", t, s))
                if self.diffuse and t % job["diffuse_discovery_ms"] == 0:
                    steps.append(Step("launch diffuse", t, s))
            if "users" in self.launchers:
                steps.append(Step("launch from users", t))
            if t - job["lookahead_ms"] - job["discovery_ms"] >= self.start_ms:
                steps.append(Step("check", t))
            solve_through(t - job["lookahead_ms"])
        solve_through(self.stop_ms)
        return steps

    def _block_of(self, instant: int) -> int:
        """Start in ms of the block that holds a solving instant."""
        after = instant * self.solve_us // 1000 - self.start_ms
        return self.start_ms + after // self.job["block_ms"] * self.job["block_ms"]

    def done(self, steps_done: int) -> int:
        """How much of the window is solved after so many steps."""
        for step in reversed(self.steps[:steps_done]):
            if step.kind in ("solve", "preview"):
                return int(clock.ms_of(step.at, self.solve_us)) - self.start_ms
        return 0

    # ------------------------------------------------------------------ what a card does (crew.py)
    def independent(self, step: Step) -> bool:
        """A launch from a station needs no chains. Which users launch depends on what was found before."""
        return step.kind in ("launch", "launch diffuse")

    def changes_chains(self, step: Step) -> bool:
        return step.kind.startswith("launch")

    def work(self, task: str, *asked):
        """One task: it changes nothing here. Objects are named by their stable ids in all that goes in and out."""
        return {"launch": self._rays, "launch diffuse": self._diffuse_rays, "launch from user": self._rays_from, "solve": self._solutions, "solve again": self._solutions_of,
                "solve diffuse": self._diffuse_solution}[task](*asked)

    def news(self, mark: dict | None) -> tuple[dict, dict]:
        """The chains of the first and third pass that came since `mark`, for learn(). The diffuse ones go with the tasks that need them."""
        known, news = mark or {}, {}
        for key in ((s["name"], p.number) for s in self.stage.stations for p in self.tracked):
            pool, had = self.pools[key], known.get(key, (0, 0))
            if len(pool.log) > had[1]:
                news[key] = {**(fresh := pool.news(*had)), "objects": self.stage.ids.stable(fresh["objects"])}
                known = {**known, key: (len(pool), len(pool.log))}
        return news, known

    def learn(self, news: dict) -> None:
        for key, fresh in news.items():
            self.pools[key].catch_up({**fresh, "objects": self.stage.ids.live(fresh["objects"])})

    def _rays(self, number: int, t: int, station: int, again: int) -> dict:
        """The chains that a launch of the first or third pass finds, with the power of their paths (launched_chains)."""
        # Rays that meet the bodies cannot find what these hide; where bodies shade, every second launch is without them
        self.stage.pose(t, bodies=not self.stage.shades or self._round(t) % 2 == 0)
        trace = next(p for p in self.tracked if p.number == number)
        # A new set of rays each time: with one seed all launches would miss the same paths (LESSONS 65)
        seed = trace.trace.seed + (self._round(t) + NEXT_LAUNCH * again if self.job["vary_seed"] else 0)
        with self.watch(f"launch_p{number}"):
            found, _ = launched_chains(self.stage, self.launchers[number], trace, self.stage.stations[station], self.stage.users(t), seed)
        return {**found, "objects": self.stage.ids.stable(found["objects"])}

    def _rays_from(self, t: int, user: int) -> list[dict]:
        """The chains of the first pass that a launch from a user to all stations finds, per station (from_users.py)."""
        self.stage.pose(t, bodies=not self.stage.shades or self._round(t) % 2 == 0)
        trace, users = next(p for p in self.tracked if p.number == 1), self.stage.users(t)
        row = int(users.rows(user))
        seed = trace.trace.seed + SEED * (user + 1) + (self._round(t) if self.job["vary_seed"] else 0)
        with self.watch("launch_users"):
            found = chains_per_station(self.stage, self.launchers["users"], trace, users.part(slice(row, row + 1)), seed)
        return [{**f, "objects": self.stage.ids.stable(f["objects"])} for f in found]

    def _diffuse_rays(self, t: int, station: int) -> tuple[list[dict], list[dict]]:
        """The scatterers that a launch of the diffuse pass finds, for some users at a time, and the records of these launches."""
        station, trace, pose, users, parts, records = self.stage.stations[station], self.diffuse, self.stage.pose(t), self.stage.users(t), [], []
        with self.watch("launch_p2"):
            for house, rows in self.stage.rooms(users.position):
                self.stage.open_house(house)
                some = users.part(rows)
                for first, last, paths, record in self.launchers[2].launches(
                        station["position"], trace.orientation(station), some.position, tx_ports=trace.ports,
                        rx_velocities=some.velocity, tx_name=station["name"], group=house):
                    records.append(record)
                    found = diffuse_chains_of(paths, self.stage, pose, some.part(slice(first, last)))
                    if len(found["ue"]):
                        parts.append(in_fixed_order({**found, "objects": self.stage.ids.stable(found["objects"])}))
        return parts, records

    def _solutions(self, instant: int, points: bool) -> list[list[dict]]:
        """Every chain of the pools that is still in use, solved at an instant: per pass, one solution per station."""
        t = clock.ms_of(instant, self.solve_us)
        present, keep_ms, out = self.stage.users(t).ids, self.job["keep_ms"], []
        for trace in self.tracked:
            tables = [self.pools[s["name"], trace.number].table() for s in self.stage.stations]
            chosen = [np.nonzero(np.isin(x["ue"], present) & (x["last_ms"] >= t - keep_ms))[0] for x in tables]
            with self.watch(f"solve_p{trace.number}"):
                out.append(solve_chains(self.stage, trace, tables, chosen, t, points=points))
            if self.stage.solver.num_unrecorded:
                self.warn("solving takes about ten times longer than it should, because a material or an antenna pattern "
                          "comes from outside sionna.rt; the results are right")
        return out

    def _solutions_of(self, number: int, chosen: list, t: int) -> list[dict]:
        """These chains of a pass, solved at t; one solution per station."""
        trace = next(p for p in self.tracked if p.number == number)
        with self.watch("gapcheck"):
            return solve_chains(self.stage, trace, [self.pools[s["name"], number].table() for s in self.stage.stations], chosen, t)

    def _diffuse_solution(self, t: int, station: int, table: dict) -> dict:
        """All rows of a table of diffuse chains, solved at t."""
        table = {**table, "objects": self.stage.ids.live(table["objects"])}
        with self.watch("preview_p2"):
            return solve_diffuse(self.stage, self.stage.stations[station], self.diffuse.ports, table, np.arange(len(table["ue"])), t,
                                 self.diffuse.trace.samples_per_src, points=True)

    # ------------------------------------------------------------------ the steps: what they ask of a card, and what comes of it
    def proceed(self, step: Step):
        return {"launch": self._launch, "launch diffuse": self._launch_diffuse, "launch from users": self._launch_from_users, "check": self._check_gap,
                "solve": self._solve, "preview": self._solve, "store": self._store}[step.kind](step)

    def _launch(self, step: Step):
        """Launches rays from one station to all users and takes the chains into its pools, and into those of the stations at the same point."""
        t, names = step.at, [self.stage.stations[s]["name"] for s in self.together[step.station]]
        answers = yield [("launch", trace.number, t, step.station, 0) for trace in self.tracked]
        for trace, found in zip(self.tracked, answers):
            pools, hits = [self.pools[name, trace.number] for name in names], [[] for _ in names]
            before = [len(pool) for pool in pools]
            for again in range(self.job["launch_max"] if trace.number == 1 else 1):
                if again:
                    found, = yield [("launch", trace.number, t, step.station, again)]
                self.launches += 1
                most = 0.0
                for name, pool, of_station in zip(names, pools, hits):
                    of_station.append(self._pooled(pool, found, name, t))
                    share = share_per_link(*(of_station[-1][k] for k in ("link", "power", "new")))
                    most = max(most, *share.values(), 0.0)
                    if t > self.start_ms or again:                  # at the very first launch everything is new
                        self.monitor.write(tick=t, station=name, **{"pass": trace.number}, chains=len(pool),
                                           **({"launch": again} if again else {}), **_summary("new_share", share))
                # what a launch finds first is what the ones before it missed
                if most <= self.job["launch_new_share"]:
                    break
            for name, pool, of_station, had in zip(names, pools, hits, before):
                self.launched[t, name, trace.number] = {k: np.concatenate([h[k] for h in of_station]) for k in ("chain", "link", "power")}
                self.fresh[name, trace.number] = np.arange(had, len(pool)) if t > self.start_ms else np.zeros(0, np.int64)

    def _launch_from_users(self, step: Step):
        """Launches rays from the users whose turn it is to all stations, and takes the chains into the pools of the first pass."""
        t, names = step.at, [s["name"] for s in self.stage.stations]
        whose = self.turns.next(self.stage.users(t).ids, self._round(t))
        answers = yield [("launch from user", t, user) for user in whose]
        gave = {}
        for user, per_station in zip(whose, answers):
            self.user_launches += 1
            most = 0.0
            for name, found in zip(names, per_station):
                pool = self.pools[name, 1]
                before, hits = len(pool), self._pooled(pool, found, name, t)
                share = share_per_link(hits["link"], hits["power"], hits["new"])
                gave.update(share)
                most = max(most, *share.values(), 0.0)
                key = (t, name, 1)
                self.launched[key] = {k: np.concatenate([v, hits[k]]) for k, v in self.launched[key].items()}
                if t > self.start_ms:
                    self.fresh[name, 1] = np.concatenate([self.fresh[name, 1], np.arange(before, len(pool))])
            self.turns.launched(user, self._round(t), most)
        if whose:
            self.monitor.write(tick=t, check="from_users", users=whose, **_summary("new_share", gave))

    def _pooled(self, pool: ChainPool, found: dict, station: str, t: int) -> dict:
        """Takes what a launch found into a pool: the rows of its chains, their links and powers, and which of them were `new`."""
        before = len(pool)
        chain = pool.add({**found, "objects": self.stage.ids.live(found["objects"])}, t)
        return {"chain": chain, "new": chain >= before, "link": self._link_of(station, found["ue"]), "power": found["power"]}

    def _launch_diffuse(self, step: Step):
        """Launches the diffuse pass of one station and takes its scatterers into the pool."""
        t, name = step.at, self.stage.stations[step.station]["name"]
        (parts, records), = yield [("launch diffuse", t, step.station)]
        pool = self.pools[name, 2]
        hits = [self._pooled(pool, found, name, t) for found in parts]
        if t > self.start_ms and hits:
            share = share_per_link(*(np.concatenate([h[k] for h in hits]) for k in ("link", "power", "new")))
            rare = {k: sum(r[k] for r in records) for k in ("suffixes", "suffixes_too_rare") if k in records[0]}
            self.monitor.write(tick=t, station=name, **{"pass": 2}, chains=len(pool), **rare, **_summary("new_share", share))

    def _check_gap(self, step: Step):
        """Solves the chains that this discovery found first at the latest instant that it came too late for. A path there
        that the store does not hold is missing in it: the measure of what discovery misses. Many are held under the
        name of another chain, as a reflection point moves from one triangle of a wall to the next."""
        t = step.at - self.job["lookahead_ms"] - self.job["discovery_ms"]
        names, present, asked = [s["name"] for s in self.stage.stations], self.stage.users(t).ids, []
        tables = {p.number: [self.pools[s, p.number].table() for s in names] for p in self.tracked}
        for number, of_pass in tables.items():
            chosen = [self.fresh[s, number] for s in names]
            chosen = [c[np.isin(table["ue"][c], present)] for c, table in zip(chosen, of_pass)]
            if sum(map(len, chosen)):
                asked.append(("solve again", number, chosen, t))
        answers = yield asked
        for (_, number, *_), solutions in zip(asked, answers):
            for name, table, solution in zip(names, tables[number], solutions):
                stored = self.stored[t, name, number]
                solution["link"] = self._link_of(name, table["ue"][solution["chain"]])
                both = {k: np.concatenate([stored[k], solution[k]]) for k in stored}
                first = first_of_same(*(both[k] for k in TELLS_APART)) == np.arange(len(both["kind"]))
                late = np.arange(len(first)) >= len(stored["kind"])
                share = share_per_link(both["link"][first], _power(both)[first], late[first])
                self.monitor.write(tick=t, station=name, **{"pass": number}, check="store_gap",
                                   **_summary("share", share),
                                   alarm=[link for link, v in share.items() if v > self.job["miss_alarm"]])

    def _solve(self, step: Step):
        """Solves every chain of the pools that is still in use, at one instant."""
        t, names, previews = clock.ms_of(step.at, self.solve_us), [s["name"] for s in self.stage.stations], []
        rows = [self._diffuse_in_use(name, t) for name in names] if step.kind == "preview" and self.diffuse else []
        by_pass, *diffuse = yield [("solve", step.at, step.kind == "preview"),
                                   *(("solve diffuse", t, i, self._diffuse_rows(name, r)) for i, (name, r) in enumerate(zip(names, rows)))]
        for trace, solutions in zip(self.tracked, by_pass):
            for name, solution in zip(names, solutions):
                table = self.pools[name, trace.number].table()
                link = self._link_of(name, table["ue"][solution["chain"]])
                self.solved.setdefault(self._block_of(step.at), []).append((step.at, name, trace.number, link, solution))
                if t % self.job["discovery_ms"] == 0:
                    self._compare(t, name, trace.number, link, solution)
                previews.append((name, trace.number, link, solution, table))
        if step.kind == "preview":
            for r, solution in zip(rows, diffuse):
                solution["chain"] = r[solution["chain"]]
            for i, station in enumerate(self.stage.stations):
                self._preview(t, station, [p[1:] for p in previews if p[0] == station["name"]], diffuse[i] if diffuse else None)

    def _diffuse_in_use(self, station: str, t: int) -> np.ndarray:
        """The rows of a station's scatterers that are to be solved at t."""
        launch = t // self.job["diffuse_discovery_ms"] * self.job["diffuse_discovery_ms"]
        return active_chains(self.pools[station, 2], self.stage.users(t), t, launch, self.job["keep_ms"])

    def _diffuse_rows(self, station: str, rows: np.ndarray) -> dict:
        """What solving them takes."""
        table = self.pools[station, 2].table()
        return {**{k: table[k][rows] for k in ("ue", "types", "prims", "vloc", "probs")}, "objects": self.stage.ids.stable(table["objects"][rows])}

    def _compare(self, t: int, station: str, number: int, link: np.ndarray, solution: dict) -> None:
        """At the time of a discovery: remembers what is stored, and says which launched paths the solution lacks."""
        self.stored[t, station, number] = {"link": link, **{k: solution[k] for k in TELLS_APART}}
        oldest = t - self.job["lookahead_ms"] - self.job["discovery_ms"]
        self.stored = {k: v for k, v in self.stored.items() if k[0] >= oldest}
        launched = self.launched.pop((t, station, number), None)
        if launched is None:
            return
        dropped, kept = solution["alias"].T
        there = np.concatenate([solution["chain"], dropped[np.isin(kept, solution["chain"])]])
        share = share_per_link(launched["link"], launched["power"], ~np.isin(launched["chain"], there))
        self.monitor.write(tick=t, station=station, **{"pass": number}, check="launch_vs_solved",
                           **_summary("missed_share", share))

    # ------------------------------------------------------------------ storing it
    def _preview(self, t: int, station: dict, solved: list, diffuse: dict | None) -> None:
        """Keeps the strongest paths of every pass with their points, for viewing. diffuse: the solution of the second one, if there is one."""
        arrays, share = {"format": PREVIEW, "tick": t, "station": station["name"]}, {}
        for number, link, solution, table in solved:
            keep, share[f"pass{number}"] = strongest(link, solution["a"], self.job["preview_top"])
            arrays.update(self._preview_rows(number, link, solution, table, keep))
        if diffuse and len(diffuse["chain"]):
            table = self.pools[station["name"], 2].table()
            link = self._link_of(station["name"], table["ue"][diffuse["chain"]])
            keep, share["pass2"], counts = enough_diffuse(
                link, diffuse["a"], [(l, s["a"]) for _, l, s, _ in solved], self.job["preview_diffuse_share"],
                self.job["preview_diffuse_min"], self.job["preview_diffuse_max"])
            self.monitor.write(tick=t, station=station["name"], check="preview_diffuse_counts", **counts)
            arrays.update(self._preview_rows(2, link, diffuse, table, keep))
        arrays["kept_power_share"] = json.dumps(share)
        self.pen.hand_over(write_arrays, self.out / "preview" / station["name"] / f"{t:07d}.npz", arrays)

    def _preview_rows(self, number: int, link, solution: dict, table: dict, keep) -> dict:
        chain = solution["chain"][keep]
        single = {k: solution[k][keep].astype(np.float32) for k in ("k_t", "k_r", "points")}
        rows = {"link": link[keep].astype(np.int32), "chain": chain, "a": solution["a"][keep], "tau": solution["tau"][keep],
                **single, "types": table["types"][chain],
                "objects": self.stage.ids.stable(table["objects"][chain]).astype(np.int32)}
        return {f"p{number}_{k}": v for k, v in rows.items()}

    def _store(self, step: Step):
        """Hands a finished block to the pen."""
        yield []
        self.pen.hand_over(self._write_block, step.at, self.solved.pop(step.at))

    def _write_block(self, start: int, solved: list) -> None:
        """Writes the solutions of one block, one file per station (on the pen's thread)."""
        stop = min((start + self.job["block_ms"]) * 1000 // self.solve_us - 1, self.stop_ms * 1000 // self.solve_us)
        for name in [s["name"] for s in self.stage.stations]:
            writer = BlockWriter(name, start, clock.ms_of(stop, self.solve_us))
            for instant, station, number, link, solution in solved:
                if station == name:
                    writer.add(number, link, instant, solution)
            file = self.out / "paths" / name / f"{start:07d}.npz"
            info = writer.write(file, self.tau_ref)
            self.blocks[f"{name}/{start:07d}"] = {"sha256": sha256(file), "bytes": file.stat().st_size, "links": info}

    # ------------------------------------------------------------------ stopping and going on
    def begin(self) -> None:
        """Writes the files that say what this run is."""
        if self.diffuse is None and not self.tracked:
            raise SystemExit("nothing to trace: the job has no pass that this scene can hold")
        records.write_scene(self.job, self.stage, self.out)
        records.write_stations(self.job, self.stage, self.passes, self.out)
        records.write_objects(self.stage, self.out)
        write_json(self.out / "links.json", self.links)
        write_json(self.out / "run.json", {**self._about(), "complete": False})
        self.monitor.cut(0)

    def save(self, checkpoint: Checkpoint, state: dict) -> None:
        """Hands the pen what is new since the last checkpoint. Only references are taken here: pools and solutions are
        never changed once they are made."""
        parts, news = {}, {}
        for (station, number), pool in self.pools.items():
            rows, entries = self._saved.get((station, number), (0, 0))
            if len(pool.log) > entries:
                fresh = pool.news(rows, entries)
                fresh["objects"] = self.stage.ids.stable(fresh["objects"])             # live ids end with the process
                news.update({f"{station}/{number}/{k}": v for k, v in fresh.items()})
                self._saved[station, number] = (len(pool), len(pool.log))
        parts["pools"] = news
        for start, solved in self.solved.items():
            written = self._saved.get(start, 0)
            if len(solved) > written:
                parts[f"block_{start}"] = solved[written:]
                self._saved[start] = len(solved)
        flat = lambda what, table: {f"{what}/{t}/{s}/{n}/{name}": v for (t, s, n), row in table.items() for name, v in row.items()}
        parts["recent"] = {**flat("launched", self.launched), **flat("stored", self.stored),
                           **{f"fresh/{s}/{n}": v for (s, n), v in self.fresh.items()}}
        state = {**state, "monitor_bytes": self.monitor.size(), "launches": self.launches, "user_launches": self.user_launches, "turns": {user: list(x) for user, x in self.turns.of.items()}}         # as it is now: the pen writes later
        self.pen.hand_over(self._write_checkpoint, checkpoint, state, parts, set(self.solved))

    def _write_checkpoint(self, checkpoint: Checkpoint, state: dict, parts: dict, open_blocks: set) -> None:
        """On the pen's thread, so after all blocks handed over before it: those are safe, and their parts can go."""
        parts = {k: _solutions_to_arrays(v) if k.startswith("block_") else v for k, v in parts.items()}
        gone = [p for p in checkpoint.parts if p.startswith("recent_")
                or (p.startswith("block_") and int(p.split("_")[1]) not in open_blocks)]
        checkpoint.save({**state, "blocks": self.blocks}, parts, gone)

    def resume(self, checkpoint: Checkpoint, state: dict, parts: list[str]) -> None:
        """Takes up the state of a checkpoint."""
        for part in parts:
            arrays = checkpoint.read(part)
            if part.startswith("pools_"):
                for key, news in _grouped(arrays, 2).items():
                    news["objects"] = self.stage.ids.live(news["objects"])
                    self.pools[key[0], int(key[1])].catch_up(news)
            elif part.startswith("block_"):
                self.solved.setdefault(int(part.split("_")[1]), []).extend(_solutions_from_arrays(arrays))
            else:
                self.fresh = {(k.split("/")[1], int(k.split("/")[2])): v for k, v in arrays.items() if k.startswith("fresh/")}
                others = {k: v for k, v in arrays.items() if not k.startswith("fresh/")}
                for (what, t, station, number), row in _grouped(others, 4).items():
                    {"launched": self.launched, "stored": self.stored}[what][int(t), station, int(number)] = row
        self._saved = {**{k: (len(p), len(p.log)) for k, p in self.pools.items()},
                       **{start: len(solved) for start, solved in self.solved.items()}}
        self.blocks, self.launches, self.user_launches = state["blocks"], state["launches"], state["user_launches"]
        self.turns = Turns(self.turns.most, self.turns.new_share, self.turns.period, state["turns"])
        self.monitor.cut(state["monitor_bytes"])

    def finish(self, facts: dict) -> None:
        """Writes the chain tables and the final run.json."""
        self.pen.finish()
        for (station, number), pool in self.pools.items():
            self._write_chains(station, number, pool)
        self.monitor.close()
        write_json(self.out / "run.json", {**self._about(), "complete": True, "blocks": dict(sorted(self.blocks.items())),
                                           "launches": self.launches, "user_launches": self.user_launches, **facts})

    def _write_chains(self, station: str, number: int, pool: ChainPool) -> None:
        start, ms = pool.discoveries()
        table = {k: v for k, v in pool.table().items() if k in pool.layout}
        table["objects"] = self.stage.ids.stable(table["objects"])
        more = None if number != 2 else {**{k: table[k] for k in ("vloc", "probs", "dyn")},
                                         "samples_per_src": np.array(self.diffuse.trace.samples_per_src)}
        identity = np.arange(len(self.stage.ids.names))
        save_chains(self.out / "chains" / f"{station}_pass{number}.npz",
                    {**table, "found_indptr": start, "found_ticks": ms}, identity, more)

    def _about(self) -> dict:
        """run.json but for its end."""
        job = self.job
        return {**records.about_run(job, self.stage, MOVING), "passes": [p.number for p in self.passes],
                "world": {"kind": self.stage.world.kind, "ue_orientation": job["world"].get("ue_orientation", "random"),
                          "spec": job["world"]},
                "time": {"start_ms": self.start_ms, "stop_ms": self.stop_ms, "solve_ms": clock.ms_of(1, self.solve_us),
                         **{k: job[k] for k in ("discovery_ms", "diffuse_discovery_ms", "lookahead_ms", "keep_ms",
                                                "block_ms", "preview_ms")}},
                "preview_top": job["preview_top"], "miss_alarm": job["miss_alarm"],
                "preview_diffuse": {k: job[f"preview_diffuse_{k}"] for k in ("share", "max", "min")},
                **{k: job[k] for k in ("vary_seed", "launch_max", "launch_new_share", "blockage")},
                "ues": len(self.stage.ue_ids), "ue_ids": self.stage.ue_ids, "links": len(self.links)}

    # ------------------------------------------------------------------ small things
    def _round(self, t: int) -> int:
        """The number of a discovery."""
        return (t - self.start_ms) // self.job["discovery_ms"]

    def _link_of(self, station: str, ue: np.ndarray) -> np.ndarray:
        """Link ids of users seen from a station: links are numbered station by station, users in order."""
        first = [s["name"] for s in self.stage.stations].index(station) * len(self.stage.ue_ids)
        return first + np.searchsorted(self.stage.ue_ids, ue)


def _at_one_point(stations: list[dict]) -> dict[int, list[int]]:
    """The numbers of the stations at each point, by the first of them."""
    points = {}
    for number, station in enumerate(stations):
        points.setdefault(tuple(np.asarray(station["position"], float).tolist()), []).append(number)
    return {numbers[0]: numbers for numbers in points.values()}


def _summary(name: str, share: dict) -> dict:
    """A share per link in two numbers, for the monitor."""
    values = list(share.values()) or [0.0]
    return {f"{name}_max": max(values), f"{name}_median": float(np.median(values))}


def _power(solution: dict) -> np.ndarray:
    return (np.abs(solution["a"]) ** 2).sum((1, 2))


def _solutions_to_arrays(solved: list) -> dict:
    """Solutions of several instants as columns, for a checkpoint. Which instant, station and pass: in `head`."""
    columns = [k for k in PER_PATH if k != "points"]                                  # points are for previews only
    return {"head": np.array([[instant, number, len(link)] for instant, _, number, link, _ in solved], np.int64),
            "station": np.array([station for _, station, *_ in solved]),
            "link": np.concatenate([link for *_, link, _ in solved]),
            **{k: np.concatenate([solution[k] for *_, solution in solved]) for k in columns}}


def _solutions_from_arrays(arrays: dict) -> list:
    out, first = [], 0
    for (instant, number, count), station in zip(arrays["head"].tolist(), arrays["station"].tolist()):
        rows = slice(first, first + count)
        solution = {k: v[rows] for k, v in arrays.items() if k in PER_PATH}
        out.append((instant, station, number, arrays["link"][rows], solution))
        first += count
    return out


def _grouped(arrays: dict, parts: int) -> dict[tuple, dict]:
    """Arrays named a/b/.../name, gathered by the first `parts` words of their name."""
    out = {}
    for key, value in arrays.items():
        *group, name = key.split("/", parts)
        out.setdefault(tuple(group), {})[name] = value
    return out
