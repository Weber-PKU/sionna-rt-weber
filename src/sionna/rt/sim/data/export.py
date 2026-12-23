"""Export the channels and paths of a run into files for other programs.

    export_run("runs/my_run", {"links": [0, 5], "t0_ms": 0, "t1_ms": 1000}, "exports/first")

exportspec.py describes the request and checks it. The folder receives
    export.json                      what was asked, what it was resolved to, status, files, timing, warnings
    H_link<id>.npy                   layout "links": complex64 [tick, frequency, user port, station port]
    <split>.pt, <split>_meta.json    layout "dataset": H complex64 [episode, tick, user, RBG, station port]
    station_gain.npy                 layout "links", if asked for: float32 [tick, user, station]; in a dataset it is part of <split>.pt
    paths_link<id>_<tick>.npz        path tables, in parts named by their first tick
    progress.json, state.json        while it runs
    export.lock                      held while a process writes the folder (exportlock)

An export that was stopped, or whose computer went down, goes on where it was when it is started again. It loses at most the
last CHECKPOINT_S seconds of work and ends with the files of an uninterrupted one. A folder belongs to one export of one run:
export.json and state.json name the run by its identity (Run.identity), and nothing is returned, continued or overwritten
that was made from another run, for another request, or is not all there. try_export() does a small piece and tells
what the whole would take.
"""
from __future__ import annotations

import io
import os
import shutil
import socket
import time
import zipfile
from pathlib import Path

import numpy as np

from . import exportlock
from . import exportspec as xs
from .channel import Antennas, Channels
from .exportlock import Busy
from .files import now, read_json, strict, write_json, write_whole
from .formats import EXPORT
from .metrics import strongest_layer
from .run import Run
from .site import code_version, engine_version

PART_BYTES = 2.5e8            # path tables held in memory before a part is written
CHECKPOINT_S = float(os.environ.get("EXPORT_CHECKPOINT_S", 20))
BATCH = 16                    # times computed together
BEFORE = {"request.json", "export.log", "test.json", "export.json", exportlock.NAME}       # may lie in the folder before an export has begun
COLUMNS = {"chain": "chain", "a": "a", "tau": "tau", "fd": "doppler", "k_t": "k_t", "k_r": "k_r", "types": "types", "objects": "objects"}


# ------------------------------------------------------------------------------------------------ the files
class LinkFiles:
    """Layout "links": one array per link, on disk while it is filled, so its size is no limit."""

    def __init__(self, plan: xs.Plan, out: Path, state: dict | None):
        self.files = {str(l["id"]): f"H_link{l['id']}.npy" for l in plan.links}
        self.H = {l["id"]: _array(out / self.files[str(l["id"])], plan.shape, state is not None) for l in plan.links}

    def put(self, c):
        self.H[c.link["id"]][c.time] = c.H

    def flush(self) -> dict:
        for H in self.H.values():
            H.flush()
        return {}

    def close(self, run: Run, gain: StationGain | None) -> dict:
        self.flush()
        self.H.clear()
        return self.files

    def clean(self):
        """Nothing is left over: the arrays were filled in their place."""


class DatasetFile:
    """Layout "dataset": one file per split for the training of schedulers. An episode is one station over a while."""

    def __init__(self, plan: xs.Plan, out: Path, state: dict | None):
        self.plan, self.out, self.part = plan, out, out / f"{plan.split}.H.tmp.npy"
        self.H = _array(self.part, plan.shape, state is not None)
        per_station = len(plan.ticks) // plan.ticks_per_episode
        self.first = {s: k * per_station for k, s in enumerate(plan.users)}
        self.row = {l["id"]: k for users in plan.users.values() for k, l in enumerate(users)}
        self.speed = np.asarray(state["speed"]) if state else np.zeros((len(plan.episodes), len(self.row) // len(plan.users)))

    def put(self, c):
        episode, tick = divmod(c.time, self.plan.ticks_per_episode)
        episode, user = self.first[c.link["station"]] + episode, self.row[c.link["id"]]
        self.H[episode, tick, user] = c.H if self.plan.user_ports == "both" else strongest_layer(c.H) if c.H.shape[1] == 2 else c.H[:, 0]
        self.speed[episode, user] += c.speed

    def flush(self) -> dict:
        self.H.flush()
        return {"speed": self.speed.tolist()}

    def close(self, run: Run, gain: StationGain | None) -> dict:
        """Write the dataset from the array that was filled on disk. The array stays until the export is recorded as done (clean), so
        whatever stops this can be made good by starting the export again."""
        import torch
        p, kmh, site = self.plan, self.speed / self.plan.ticks_per_episode * 3.6, run.info.get("site")
        self.H.flush()
        content = {"H": torch.from_numpy(self.H), "speed_kmh": torch.tensor(kmh.mean(1), dtype=torch.float32),
                   "user_speed_kmh": torch.tensor(kmh, dtype=torch.float32), "scenario": torch.zeros(len(p.episodes), dtype=torch.int64),
                   "scenarios": [site], **({} if gain is None else {"station_gain": torch.from_numpy(gain.of_episodes())})}
        write_whole(self.out / f"{p.split}.pt", lambda f: torch.save(content, f))
        del self.H, content
        combined = p.ue_element.num_slants > 1 and p.user_ports == "combined"
        write_json(self.out / f"{p.split}_meta.json", [{
            "scenario": site, "carrier_frequency": run.info["frequency_hz"], "subcarrier_spacing": p.scs_hz, "num_prb": p.num_prb,
            "rbg_size": p.rbg_size, "num_users": p.shape[2], "bs_rows": p.bs_array.num_rows, "bs_cols": p.bs_array.num_cols,
            "num_tti": p.shape[1], "tti_s": p.step_ms * 1e-3, "num_episodes": p.shape[0], "axes": p.axes, "bs_array": p.bs_array.to_dict(),
            "ut_array": p.ue_element.to_dict(), "ut_combining": "strongest receive direction per RBG and tick, one layer" if combined else None,
            "source": "ray tracing", "run": run.name, "episodes": p.episodes, "ue_ids": {s: [l["ue"] for l in v] for s, v in p.users.items()},
            **({} if gain is None else {"station_gain": {"axes": ["episode", "user", "station"], "stations": p.gain_stations, "means": GAIN_MEANS}}),
            "power_scale": "none: H holds the physical path gain. No transmit power, noise or other-cell interference is folded in"}])
        return {"dataset": f"{p.split}.pt", "meta": f"{p.split}_meta.json"}

    def clean(self):
        self.part.unlink(missing_ok=True)


GAIN = "station_gain.npy"
GAIN_MEANS = ("mean of |H|^2 over frequencies, user ports and station ports, for the antennas and paths of this export. Times the transmit power of a station it is what "
              "one antenna of the user receives while the station sends to others with all its power. NaN: the run has no such link")


class StationGain:
    """How strongly each user receives every station, at every time: mean |H|^2 of each link, exported or not."""

    def __init__(self, plan: xs.Plan, out: Path, resume: bool):
        self.plan, self.path = plan, out / (GAIN if plan.layout == "links" else f"{plan.split}.gain.H.tmp.npy")
        self.user, self.station = ({x: k for k, x in enumerate(names)} for names in (plan.gain_users, plan.gain_stations))
        self.G = _array(self.path, (len(plan.ticks), len(self.user), len(self.station)), resume, np.float32)
        if not resume:                                        # a user who is absent receives nothing; a link that the run does not have is unknown
            self.G[:] = np.nan
            for l in [*plan.links, *plan.others]:
                self.G[:, self.user[l["ue"]], self.station[l["station"]]] = 0

    def put(self, c):
        self.G[c.time, self.user[c.link["ue"]], self.station[c.link["station"]]] = (np.abs(c.H) ** 2).mean(dtype=float)

    def of_episodes(self) -> np.ndarray:
        """[episode, user, station], users in the order of the episode, on average over its times."""
        p, per = self.plan, self.plan.ticks_per_episode
        first = {e["station"]: k for k, e in reversed(list(enumerate(p.episodes)))}
        rows = [(k - first[e["station"]], [self.user[l["ue"]] for l in p.users[e["station"]]]) for k, e in enumerate(p.episodes)]
        return np.stack([np.asarray(self.G[n * per:(n + 1) * per][:, users], float).mean(0) for n, users in rows]).astype(np.float32)

    def unknown(self) -> int:
        return int(np.isnan(self.G[0]).sum())

    def close(self):
        self.G.flush()
        self.G = None


def _array(path: Path, shape, resume: bool, dtype=np.complex64):
    """An array on disk: a new one, or the one an interrupted export left."""
    if not resume:
        return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=tuple(shape))
    old = np.lib.format.open_memmap(path, mode="r+")
    if old.shape != tuple(shape) or old.dtype != dtype:
        raise RuntimeError(f"{path.name} does not belong to this export")
    return old


class PathTables:
    """Tables of paths: per link, arrays p<pass>_<column> with one row per path and time, in parts of bounded size."""

    def __init__(self, out: Path, files: dict | None = None):
        self.out, self.rows, self.bytes, self.files = out, {}, 0, files or {}

    def add(self, link: int, tick, paths: dict):
        for number, p in paths.items():
            if len(p):
                table = {"tick": np.full(len(p), tick, np.int32 if isinstance(tick, int) else np.float64),
                         **{name: x for name, k in COLUMNS.items() if (x := getattr(p, k)) is not None}}
                self.rows.setdefault(link, {}).setdefault(number, []).append(table)
                self.bytes += sum(x.nbytes for x in table.values())

    @staticmethod
    def arrays(passes: dict) -> dict:
        return {f"p{n}_{k}": np.concatenate([t[k] for t in tables]) for n, tables in passes.items() for k in tables[0]}

    def flush(self):
        for link, passes in self.rows.items():
            t = min(table["tick"][0] for tables in passes.values() for table in tables)
            name = f"paths_link{link}_{int(t):07d}{'' if t == int(t) else f'{t % 1:.3f}'[1:]}.npz"
            np.savez_compressed(self.out / name, **self.arrays(passes))
            if name not in self.files.setdefault(str(link), []):
                self.files[str(link)].append(name)
        self.rows, self.bytes = {}, 0

    def packed_bytes(self) -> int:
        """Size on disk of what is held now."""
        size = 0
        for passes in self.rows.values():
            f = io.BytesIO()
            np.savez_compressed(f, **self.arrays(passes))
            size += f.tell()
        return size


# ------------------------------------------------------------------------------------------------ the work
def channels_of(run: Run, plan: xs.Plan) -> Channels:
    """What computes the channels a plan asks for."""
    names = xs.material_names(run.objects)
    keep = (lambda types, objects: plan.keep(types, objects, names)) if plan.filters else None
    antennas = Antennas(plan.bs_array, plan.ue_element, plan.bs_orientation, plan.ue_orientation, plan.tau_ref)
    return Channels(run, antennas, plan.freqs, plan.passes, plan.solves_diffuse, keep, plan.device)


def _by_station(plan: xs.Plan) -> list[tuple[str, list]]:
    stations = {}
    for l in [*plan.links, *plan.others]:
        stations.setdefault(l["station"], []).append(l)
    return list(stations.items())


class _Export:
    """One export from its first or last checkpoint to its end: station by station, time by time. At a checkpoint the files are
    flushed and state.json says how far they are complete; what came after is done again, with the same result."""

    def __init__(self, run: Run, plan: xs.Plan, out: Path, record: dict):
        self.run, self.plan, self.out, self.record = run, plan, out, record
        self.begin, self.stations = time.time(), _by_station(plan)
        old = _state(run, out)
        self.at = (old["station"], old["tick"]) if old else (0, 0)
        self.done, self.absent, self.before = (old["done"], old["absent"], old["seconds"]) if old else (0, 0, 0.0)
        if old:
            record.update(sessions=old["sessions"] + 1, resumed_at=self.done)
        self.channels = channels_of(run, plan)
        self.sink = (DatasetFile if plan.layout == "dataset" else LinkFiles)(plan, out, old) if plan.channels else None
        self.tables = PathTables(out, old["tables"] if old else None) if plan.paths else None
        self.gain = StationGain(plan, out, old is not None) if plan.station_gain else None
        self.exported = {l["id"] for l in plan.links}
        self.batch = 1 if plan.solves_diffuse else BATCH
        self.total, self.first, self.loop = len(plan.ticks) * (len(plan.links) + len(plan.others)), self.done, time.time()
        self.saved = self.told = self.loop

    def go(self):
        times = self.plan.ticks
        for s in range(self.at[0], len(self.stations)):
            i = self.at[1] if s == self.at[0] else 0
            while i < len(times):
                self._some(*self.stations[s], times[i:i + self.batch], i)
                i = min(i + self.batch, len(times))
                self._note(s, i, last=i == len(times))
        self._finish()

    def _some(self, station: str, links: list, times: list, first: int):
        found = self.channels.at(station, links, times, self.sink is not None)
        for c in found:
            exported, tick = c.link["id"] in self.exported, times[c.time]
            if exported and self.tables is not None:
                self.tables.add(c.link["id"], tick, c.paths)
            c.time += first
            if exported and self.sink is not None:
                self.sink.put(c)
            if self.gain is not None:
                self.gain.put(c)
        self.done += len(links) * len(times)
        self.absent += sum(l["id"] in self.exported for l in links) * len(times) - sum(c.link["id"] in self.exported for c in found)

    def _note(self, station: int, tick: int, last: bool):
        """Write a checkpoint and the progress when they are due."""
        t = time.time()
        if last or t - self.saved > CHECKPOINT_S or self.tables is not None and self.tables.bytes > PART_BYTES:
            if self.tables is not None:
                self.tables.flush()
            if self.gain is not None:
                self.gain.G.flush()
            write_json(self.out / "state.json", {
                "format": EXPORT, "run": self.run.identity["digest"], "station": station, "tick": tick, "done": self.done, "absent": self.absent, "sessions": self.record.get("sessions", 1),
                "seconds": self.seconds(), "tables": self.tables.files if self.tables else {}, **(self.sink.flush() if self.sink else {})})
            self.saved = time.time()
        if t - self.told > 1 or self.done == self.total:
            self.told = t
            left = (t - self.loop) / max(self.done - self.first, 1) * (self.total - self.done)
            write_json(self.out / "progress.json", {"done": self.done, "total": self.total, "elapsed_s": round(self.seconds(), 1), "left_s": round(left, 1)})

    def seconds(self) -> float:
        """Working time over all sessions."""
        return self.before + time.time() - self.begin

    def _finish(self):
        r, n = self.record, max(self.done - self.first, 1)
        if self.absent:
            r["warnings"].append(f"{self.absent} of {len(self.plan.ticks) * len(self.plan.links)} link ticks have no user in the world; their channel is zero")
        if self.sink is not None:
            r["files"]["H"] = self.sink.close(self.run, self.gain)
        if self.gain is not None:
            if self.gain.unknown():
                r["warnings"].append(f"{self.gain.unknown()} pairs of a user and a station have no link in this run; their station_gain is NaN, and a sum over stations lacks them")
            self.gain.close()
            if self.plan.layout == "links":
                r["files"]["station_gain"] = GAIN
        if self.tables is not None:
            r["files"]["paths"] = self.tables.files
        r["timing"] = {"load_s": round(self.loop - self.begin, 2), "link_tick_s": (time.time() - self.loop) / n, "link_ticks": n}
        r["seconds"] = round(self.seconds(), 1)

    def clean(self):
        """Remove what only an interrupted export needs. Not before export.json says that this one is done."""
        if self.sink is not None:
            self.sink.clean()
        if self.gain is not None and self.plan.layout == "dataset":
            self.gain.path.unlink(missing_ok=True)
        _remove_state(self.out)


def _remove_state(out: Path):
    for name in ("state.json", "progress.json"):
        (out / name).unlink(missing_ok=True)


def export_run(folder, request: dict, out) -> dict:
    """Export a run into the folder `out`, or go on with an export that was interrupted there. Returns the record
    (export.json). ExportError: the request cannot be carried out; Busy: another process is writing `out`."""
    with exportlock.writing(out):
        return _export(folder, request, Path(out))


def _export(folder, request: dict, out: Path) -> dict:
    run, request = Run.open(folder), strict(request)
    old = _earlier(out, run, request)
    record = {"format": EXPORT, "status": "running", "created": old.get("created") or now(), "request": request,
              "run": {**run.identity, "frequency_hz": run.info["frequency_hz"]},
              "host": socket.gethostname(), "code_version": code_version(), "warnings": []}
    try:
        _whole(run)
        plan = plan_for(run, request)
        record.update(_resolved(plan), files={})
    except (xs.ExportError, ValueError) as e:                 # a viewer that made the folder must learn why nothing came of it
        if not old:
            write_json(out / "export.json", {**record, "status": "error", "error": str(e), "finished": now()})
        raise
    changed = [k for k in _resolved(plan) if k in old and old[k] != strict(record[k])]
    if changed:
        raise xs.ExportError(f"{out} was made when the same request meant something else ({', '.join(changed)}); give a new folder")
    if old.get("status") == "done":
        for rest in out.glob("*.H.tmp.npy"):                  # it ended between its last record and its last cleaning
            rest.unlink()
        _remove_state(out)
        return old
    _has_room(plan, out)
    try:
        work = _Export(run, plan, out, record)
        write_json(out / "export.json", record)
        work.go()
        record.update(status="done", finished=now(), sionna_rt=engine_version(),
                      sizes={name: (out / name).stat().st_size for name in files_of(record)},
                      bytes=sum((out / name).stat().st_size for name in files_of(record)))
    except BaseException as e:                              # an interruption too: whoever looks at the folder must learn why it ended
        record.update(status="error", error=str(e) if isinstance(e, xs.ExportError) else f"{type(e).__name__}: {e}", finished=now())
        raise
    finally:
        write_json(out / "export.json", record)
    work.clean()                                            # only now: until the record says so, the export is not done
    return record


def _earlier(out: Path, run: Run, request: dict) -> dict:
    """The record of the export that the folder holds, {} if none has begun there. ExportError if it holds anything else than an
    export of this run for this request, or if that export says it is done and is not all there."""
    old = read_json(out / "export.json", {})
    if "run" not in old:                                      # nothing has begun: the folder must be free
        other = sorted(f.name for f in out.iterdir() if f.name not in BEFORE)
        if other:
            raise xs.ExportError(f"{out} holds other files ({', '.join(other[:3])}{', ...' if len(other) > 3 else ''}); give a new folder")
        return {}
    if old.get("format") != EXPORT or old.get("request") != request:
        raise xs.ExportError(f"{out} holds another export; give a new folder")
    if any(old["run"].get(k) != v for k, v in run.identity.items()):
        raise xs.ExportError(f"{out} holds an export of another run ({old['run'].get('name')}, made {old['run'].get('created')}); give a new folder")
    wrong = export_problems(out, old) if old.get("status") == "done" else []
    if wrong:
        raise xs.ExportError(f"{out} says it is done, but {wrong[0]}; remove the folder and export again")
    return old


def _has_room(plan: xs.Plan, out: Path):
    """Refuse an export whose channels do not fit on the disk, before hours are spent on it. What the folder holds already counts."""
    need = plan.bytes_peak() - sum(f.stat().st_size for f in out.glob("*.npy"))
    free = shutil.disk_usage(out).free
    if need > free:
        raise xs.ExportError(f"the channels need {need / 1e9:.1f} GB while they are written, and the disk of {out} has {free / 1e9:.1f} GB free")


def _state(run: Run, out: Path) -> dict | None:
    """The last checkpoint of an interrupted export of this run, None if it has not got that far."""
    state = read_json(out / "state.json")
    if state is not None and (state.get("format"), state.get("run")) != (EXPORT, run.identity["digest"]):
        raise xs.ExportError(f"the checkpoint in {out} belongs to another export; give a new folder")
    return state


def _whole(run: Run):
    """Refuse a run whose missing paths would come out as channels of zeros."""
    if not run.complete:
        raise xs.ExportError(f"the run {run.name} is not finished")
    missing = run.missing()
    if missing:
        raise xs.ExportError(f"the run {run.name} is damaged: {missing[0]} is missing" + (f", and {len(missing) - 1} more" if missing[1:] else ""))


def files_of(record: dict) -> list[str]:
    """The names of all files that a record of an export lists, whatever their arrangement."""
    names, look = [], [record.get("files") or {}]
    while look:
        x = look.pop()
        if isinstance(x, str):
            names.append(x)
        else:
            look += list(x.values()) if isinstance(x, dict) else list(x)
    return sorted(names)


def export_problems(out, record: dict | None = None) -> list[str]:
    """What is wrong with an export that says it is done: files that are missing, cut off or of another shape. Nothing is read
    but the headers."""
    out = Path(out)
    record = read_json(out / "export.json") if record is None else record
    if record.get("format") != EXPORT or not record.get("sizes"):
        return [f"it has the format {record.get('format')!r}; this version reads {EXPORT!r} only"]
    bad = []
    for name in files_of(record):
        file, size = out / name, record["sizes"].get(name)
        if not file.is_file():
            bad.append(f"{name} is missing")
        elif size != file.stat().st_size:
            bad.append(f"{name} has {file.stat().st_size} bytes instead of {size}")
        else:
            bad += [f"{name} {why}" for why in _wrong_in(file, *((record["station_gain"]["shape"], np.float32) if name == GAIN else (record.get("shape"), np.complex64)))]
    return bad


def _wrong_in(file: Path, shape, dtype=np.complex64) -> list[str]:
    try:
        if file.suffix == ".npz":
            with np.load(file) as z:
                z.files
        elif file.suffix == ".npy":
            H = np.load(file, mmap_mode="r")
            if H.dtype != dtype or shape and list(H.shape) != list(shape):
                return [f"holds {H.dtype} {list(H.shape)} instead of {np.dtype(dtype)} {list(shape or [])}"]
        elif file.suffix == ".pt" and shape and file.stat().st_size < 8 * np.prod(shape, dtype=np.int64):
            return ["is shorter than its channels"]
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        return [f"cannot be read ({e})"]
    return []


def plan_for(run: Run, request: dict) -> xs.Plan:
    """The checked request for a run, every default resolved."""
    return xs.plan(run.info, run.links, list(run.stations.values()), run.objects, request)


def _resolved(p: xs.Plan) -> dict:
    """What a request was resolved to, as export.json records it."""
    facts, angles = p.summary()["facts"], lambda o: None if o is None else o.tolist()
    return {"channels": p.channels, "paths": p.paths, "layout": p.layout, "shape": p.shape, "axes": p.axes, "diffuse": p.diffuse, "filters": p.filters,
            "ticks": {"start_ms": p.ticks[0], "stop_ms": p.ticks[-1], "step_ms": p.step_ms, "count": len(p.ticks)},
            "links": [{k: l[k] for k in ("id", "station", "ue")} for l in p.links],
            **({"station_gain": {"axes": ["tick", "user", "station"] if p.layout == "links" else ["episode", "user", "station"],
                                 "shape": [len(p.ticks), len(p.gain_users), len(p.gain_stations)] if p.layout == "links" else [len(p.episodes), p.shape[2], len(p.gain_stations)],
                                 **({"users": p.gain_users} if p.layout == "links" else {}), "stations": p.gain_stations, "means": GAIN_MEANS}} if p.station_gain else {}),
            "grid": {"at": p.freq, **{k: facts[k] for k in ("carrier_hz", "bandwidth_hz", "num_prb", "scs_hz", "rbg_size", "spacing_hz")},
                     "freqs_hz": p.freqs.tolist()},
            "antennas": {"station": p.bs_array.to_dict(), "ue": p.ue_element.to_dict(), "tau_ref": p.tau_ref,
                         "station_orientation_rad": angles(p.bs_orientation), "ue_orientation_rad": angles(p.ue_orientation), "port_order": xs.PORT_ORDER}}


# ------------------------------------------------------------------------------------------------ a trial
def try_export(folder, request: dict, out) -> dict:
    """What a whole export would take, from a small piece of it; written to out/test.json and returned:
        load_s        starting: libraries, scene, kernels
        link_tick_s   {station: seconds per link and time}
        decode_s      seconds per link and block of the store
        path_bytes    size of the path tables per link and time, None without tables
        sample        {link, tick, db}: one channel to look at
    The piece is one batch of times in the middle, for two stations and two of their links (with a diffuse pass that is
    solved again: all links, which share its cost). It is computed twice, and the second time counts."""
    begin, out = time.time(), Path(out)
    run = Run.open(folder)
    plan = plan_for(run, request)
    make, batch = channels_of(run, plan), 1 if plan.solves_diffuse else BATCH
    middle = max(0, len(plan.ticks) // 2 - batch // 2)
    times, load = plan.ticks[middle:middle + batch], time.time() - begin
    per, decode, sizes, sample = {}, [], [], None
    for station, links in sorted(_by_station(plan), key=lambda x: -len(x[1]))[:2]:
        some = links if plan.solves_diffuse else [links[k] for k in sorted({0, len(links) - 1})]
        n = len(some) * len(times)
        decode.append(_seconds(lambda: run.prepare(some, times[0])) / len(some))
        first = _seconds(lambda: make.at(station, some, times, plan.channels))
        tables, found = PathTables(out), []
        again = _seconds(lambda: found.extend(make.at(station, some, times, plan.channels)))
        load += max(0.0, first - again)
        if plan.paths:
            for c in found:
                tables.add(c.link["id"], times[c.time], c.paths)
            again += _seconds(lambda: sizes.append(tables.packed_bytes() / n))
        per[station] = again / n
        shown = next((c for c in found if c.H is not None), None)
        if sample is None and shown is not None:
            level = 20 * np.log10(np.maximum(np.abs(shown.H), 1e-15)).reshape(len(shown.H), -1)
            sample = {"link": shown.link["id"], "tick": times[shown.time], "db": np.round(level, 1).tolist()}
    result = {"load_s": load, "link_tick_s": per, "decode_s": float(np.mean(decode)), "path_bytes": float(np.mean(sizes)) if sizes else None, "sample": sample}
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "test.json", result)
    return result


def _seconds(work) -> float:
    t = time.time()
    work()
    return time.time() - t
