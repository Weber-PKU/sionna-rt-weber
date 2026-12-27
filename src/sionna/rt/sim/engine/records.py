"""The index files of a run folder: what was traced, where, and with what (docs: RUN_FORMAT).

A run folder explains itself: beside the paths it holds the scene that was traced, the world, and the tables of links,
stations and objects. Still and moving runs write them with the same functions.
"""
from __future__ import annotations

import math
import platform
import shutil
import time
from pathlib import Path
from xml.etree import ElementTree

from ..data.files import write_json
from ..data.jobspec import Job
from ..data.site import code_version, engine_version, site_version
from .passes import TracePass
from .stage import Stage


def write_scene(job: Job, stage: Stage, out: Path) -> None:
    """Copies the scene into scene/, the world and its bodies if there is one, and what the path modifiers need."""
    from ..propagation import save_modifiers
    copy_scene(stage.scene_xml or job.scene_xml(), out / "scene")
    save_modifiers(stage.modifiers, out)
    if stage.world is None:
        return
    write_json(out / "world.json", stage.world.describe())
    _copy({Path(part["ply"]) for part in stage.world.agent_parts()}, out / "scene" / "agents")
    if job["world"]["kind"] == "generated":
        from ..world.generated import world_data
        _copy([world_data(job["world.id"]) / name for name in ("agents.json", "traj.npz")], out / "world")


def copy_scene(source: Path, folder: Path) -> None:
    """Copies a scene file to folder/scene.xml, with the files that it names and no others. Those below the scene file keep their
    place beside it. Others go to meshes/, and the copy of the scene file then names them there."""
    source = Path(source).resolve()
    tree, places, moved = ElementTree.parse(source), {}, False
    for entry in tree.iter("string"):
        if entry.get("name") != "filename":
            continue
        file = (source.parent / entry.get("value")).resolve()
        if file.is_relative_to(source.parent):
            places.setdefault(file, file.relative_to(source.parent).as_posix())
        else:
            places.setdefault(file, f"meshes/{len(places)}_{file.name}")
        if Path(entry.get("value")) != Path(places[file]):
            moved = True
            entry.set("value", places[file])
    folder.mkdir(parents=True, exist_ok=True)
    if moved:
        tree.write(folder / "scene.xml", encoding="utf-8")
    else:                                                    # byte by byte, so that its checksum stays
        shutil.copy(source, folder / "scene.xml")
    for file, place in places.items():
        _copy([file], (folder / place).parent, Path(place).name)


def _copy(files, folder: Path, name: str | None = None) -> None:
    for file in files:
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(file, folder / (name or file.name))


def write_stations(job: Job, stage: Stage, passes: list[TracePass], out: Path) -> None:
    """stations.json: the stations with the antennas they are meant to have and the ports they were traced with."""
    panel = job.system()["panel"]
    write_json(out / "stations.json", [
        {"name": s["name"], "position": s["position"], "orientation": s["orientation"],
         "azimuth_deg": math.degrees(s["orientation"][0]), "downtilt_deg": math.degrees(s["orientation"][1]),
         "panel": panel.to_dict(), "traced_ports": {p.name: p.ports.to_dict() for p in passes},
         "traced_orientation": {p.name: p.orientation(s) for p in passes},
         **{k: s[k] for k in ("site", "sector") if k in s}} for s in stage.stations])


def write_objects(stage: Stage, out: Path, materials: bool = False) -> None:
    """objects.json: the objects by stable id. materials: with the electrical properties of each."""
    write_json(out / "objects.json", stage.object_table(materials))


def object_table(stage: Stage, materials: bool) -> dict:
    table = {}
    for name, obj in stage.scene.objects.items():
        table[int(stage.ids.stable(int(obj.object_id)))] = {
            "name": name, "entry": stage.entry_of.get(name), "material": obj.radio_material.name,
            **(material_of(obj.radio_material) if materials else {"dynamic": False, "agent": None, "part": None})}
    if stage.bodies is not None:
        for live, about in stage.bodies.object_table().items():
            table[int(stage.ids.stable(int(live)))] = about
    return table


def material_of(material) -> dict:
    """The electrical properties of a radio material as plain numbers (NaN where it has none)."""
    first = lambda v: float(v[0]) if hasattr(v, "__len__") else float(v)
    pattern = getattr(material, "scattering_pattern", None)
    fields = {"eps_r": "relative_permittivity", "sigma": "conductivity", "thickness_m": "thickness",
              "S": "scattering_coefficient", "K_x": "xpd_coefficient"}
    return {**{k: first(getattr(material, name, math.nan)) for k, name in fields.items()},
            "pattern": type(pattern).__name__, "alpha_r": first(getattr(pattern, "alpha_r", math.nan))}


def about_run(job: Job, stage: Stage, format_id: str) -> dict:
    """The part of run.json that every run has."""
    system = job.system()
    return {"format": format_id, "name": job["name"], "note": job["note"], "site": job["site"], "scene": job["scene"],
            "library_version": job["library_version"], "frequency_hz": job["system.carrier_hz"],
            "pass1": job["pass1"], "pass2": job["pass2"], "pass3": job["pass3"], "guard": job["guard"],
            "material_overrides": job["material_overrides"], "object_ids": "stable: rank of the object name",
            "system": {"panel": system["panel"].to_dict(), "ue": system["ue"].to_dict(),
                       **{k: system[k] for k in ("num_prb", "scs_hz", "rbg_size")}},
            "modifiers": [m.describe() for m in stage.modifiers],
            "stations": [s["name"] for s in stage.stations], "sionna_rt": engine_version(),
            "host": platform.node(), "code_version": code_version(), "site_version": site_version()}


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")
