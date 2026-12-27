"""What a new simulation can choose from at the current site: its scene, stations, users and worlds, and every field of a job.

The viewer's New simulation page and `sim options` show this. Read from the site's files; no Mitsuba and no GPU.
"""
from __future__ import annotations

import json
from pathlib import Path

from sionna.rt.sim.propagation.materials import entry_law, evidence, load_library, scattering_at

from . import fields, site
from .exportspec import INTERFACE
from .jobspec import USER_FIELDS, Job

# What a new station can be. Heights: TR 38.901 Table 7.2-1; bearings and downtilt of the sites with sectors: Table 7.8-1, for 10 elements above
# each other. The single panel looks at the ground 55 m away.
SITE_PRESETS = [
    {"id": "macro", "label": "Macro site, three sectors", "what": "Three panels on one mast, 120 degrees apart, each a cell of its own.", "sectors": 3, "height_m": 25.0,
     "azimuth_deg": 30.0, "downtilt_deg": 12.0, "source": "TR 38.901 Tables 7.2-1 and 7.8-1, UMa"},
    {"id": "micro", "label": "Street site, three sectors", "what": "The same at the height of a street lamp.", "sectors": 3, "height_m": 10.0,
     "azimuth_deg": 30.0, "downtilt_deg": 12.0, "source": "TR 38.901 Tables 7.2-1 and 7.8-1, UMi street canyon"},
    {"id": "panel", "label": "One panel", "what": "One cell that looks one way; behind it a user gets little.", "sectors": 1, "height_m": 10.0,
     "azimuth_deg": 0.0, "downtilt_deg": 10.3, "source": "our choice"},
]


def options() -> dict:
    """The answer of `sim options`."""
    root, name = site.site_root(), site.site_id()
    channels, scene = root / f"channels/{name}", site.site_scene()
    template = Job.new_moving("", "", 0, 1000, scene)
    stations, panel = template.stations(), template.system()["panel"].to_dict()
    crowns = template.scene_xml().parent.parent / "crowns.json"                 # a scene with trees is offered with their leaves: they decide which station is strongest (LESSONS 73)
    trees = {"foliage": {"model": "crowns", "season": "leaf"}} if crowns.is_file() else {}
    return {"interface": INTERFACE, "site": name, "root": str(root), "scene": scene, "scene_folder": str(template.scene_xml().parent),
            "stations": [s["name"] for s in stations], "station_list": [{**s, "panel": panel} for s in stations],
            "site_presets": SITE_PRESETS, "bands": evidence(fields.default("library_version"))["bands"], "materials": materials(fields.default("library_version")),
            "material_sources": evidence(fields.default("library_version"))["sources"], "users_files": users_files(root, name), "worlds": [w for d in sorted((channels / "worlds").glob("*")) if (w := world(d))],
            "buildings": buildings(template), "cars": cars(),
            "tracked": {**template.fields, **trees}, "static": {**Job.new_still("", "", scene).fields, **trees}, "fields": fields.FIELDS,
            "names": sorted({f.stem for kind in ("static", "track") for f in (root / "jobs" / kind).glob("*.json")})}


def materials(version: int) -> list[dict]:
    """The materials of a library at each of its bands: [{id, label, bands: {band id: {eps_r, sigma, thickness_m, kind, source, note, scattering: {S,
    kind, source, whole: all that a job writes into `scattering` to keep it}}}}]. kind: measured, formula (within its range), estimated or assumed. source: a key of the answer's `material_sources`, {id: {title,
    year, where, url, read: how much of it was read}}. A glazing has the values of the sheet that stands for it."""
    library, known, out = load_library(version), evidence(version), []
    for key, rows in known["entries"].items():
        bands = {}
        for band in known["bands"]:
            row, ghz = rows[band["id"]], band["carrier_hz"] / 1e9
            _, eps, sigma, thickness = entry_law(library, key, ghz)
            s = scattering_at(library["entries"][key], ghz)
            bands[band["id"]] = {"eps_r": float(f"{eps:.4g}"), "sigma": float(f"{sigma:.4g}"), "thickness_m": float(f"{thickness:.4g}"), "kind": row["kind"], "source": row["source"],
                                 "note": row.get("note", ""), "scattering": {"S": s.get("S", 0.0), "whole": {k: v for k, v in s.items() if k != "S_range"}, "kind": row["scattering"]["kind"], "source": row["scattering"]["source"], "note": row["scattering"].get("note", "")}}
        out.append({"id": key, "label": key.replace("_", " "), "bands": bands})
    return out


def buildings(job: Job) -> list[dict]:
    """The buildings of the site that can hold users: [{name, boxes [[x0, x1, y0, y1, height], ...], storey_m, floors, floors_of: those of each box}]."""
    from sionna.rt.sim.world.houses import Houses
    houses = Houses.of_job(Job({**job.fields, "buildings": {}}, job._root))
    return [{**{k: v for k, v in h.to_dict().items() if k != "walls"}, "floors_of": h.floors_of(h.boxes[:, 4]).tolist()} for h in houses.houses]


def cars() -> list[dict]:
    """The cars that a user can sit in: [{id, size [length, width, height], device [x, y, z], loss_db, spread_db, speed_limit_kmh, max_speed_limit_kmh}]. The
    loss is None where it was not measured. The limit holds unless a world or a body has its own, up to the last one."""
    from sionna.rt.sim.world.gen.clearance import FASTEST_KMH, SPEED_LIMIT_KMH
    from sionna.rt.sim.world.generated import assets_folder
    folder = assets_folder()
    assets = json.loads((folder / "assets.json").read_text(encoding="utf-8"))["assets"]
    loss = json.loads((folder / "loss.json").read_text(encoding="utf-8")) if (folder / "loss.json").exists() else {}
    return [{"id": k, "size": a["dimensions_m"], "device": a["ue_mount_m"], "loss_db": loss.get(k, {}).get("mean_db"), "spread_db": loss.get(k, {}).get("sd_db"),
             "speed_limit_kmh": SPEED_LIMIT_KMH["car"], "max_speed_limit_kmh": FASTEST_KMH["car"]}
            for k, a in assets.items() if a["class"] == "car" and "ue_mount_m" in a]


def users_files(root: Path, name: str) -> list[dict]:
    """The files of a site from which a still scene can take its users: [{file, users, stations}], the newest links_v<k>.json first and
    those without a version last."""
    out, versions = [], site.links_files(root, name)
    for f in sorted((root / f"channels/{name}").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        rows = d.get("probes") if isinstance(d, dict) else None
        if rows and d.get("base_stations") and USER_FIELDS <= set(rows[0]):
            out.append({"file": f.relative_to(root).as_posix(), "users": len({r["ue"] for r in rows}), "stations": [b["name"] for b in d["base_stations"]]})
    return sorted(out, key=lambda x: versions.index(x["file"]) if x["file"] in versions else len(versions))


def world(folder: Path) -> dict | None:
    """{id, folder, duration_ms, users, inside, in_cars, bodies: {class: count}} of a generated world, None if `folder` holds none. inside, in_cars: those
    of its users who are in a building or sit in a car, and get no paths unless a job lets waves in."""
    f = folder / "data" / "agents.json"
    if not f.exists():
        return None
    meta, bodies = json.loads(f.read_text(encoding="utf-8")), {}
    for a in meta["agents"]:
        kind = a.get("class", a["asset_id"])
        bodies[kind] = bodies.get(kind, 0) + 1
    body = {a["id"]: a for a in meta["agents"]}
    inside, in_cars = ([u["id"] for u in meta["ues"] if of(body.get(u.get("agent_id"), {}))] for of in (lambda a: a.get("building"), lambda a: a.get("class") == "car"))
    return {"id": folder.name, "folder": str(f.parent), "duration_ms": meta.get("duration_ms"), "users": [u["id"] for u in meta["ues"]], "inside": inside, "in_cars": in_cars, "bodies": bodies}
