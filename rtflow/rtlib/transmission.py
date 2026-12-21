"""Third pass: transmission through thin outdoor objects.

Sionna switches refraction on or off for the whole scene (PathSolver(refraction=...)), and models it as straight-
through transmission through a sheet whose material carries a slab thickness (ITU-R P.2040 single slab, no Snell
bending). That is right for thin, uniform sheets (glass panels, thin partitions) and wrong for:
  * closed solids such as trunks, clutter boxes and planters: a ray that crosses one meets two sheets and is charged
    two full slabs;
  * hollow building shells: the material library gives lossy walls a 1 m half-space-equivalent slab for reflection
    (library v1, rt_thickness_m), and the shells have no interior; going in and out of a building costs at least
    35 dB in TR 38.901, which the shell does not reproduce (LESSONS 21).
The first pass therefore keeps refraction off. The third pass traces the same base station with refraction on and
keeps only the paths with at least one refraction, every one of which happens on an object bound to a library entry
that may transmit (job field pass3.transmit_entries). The kept paths are disjoint from the first pass, which has no
refraction, and refraction is linear in the incident field, so the third pass is traced with V/H ports at both ends
like the first and the three passes add (LESSONS 16). Paths with a refraction and a diffuse reflection are not
modelled (the diffuse pass runs without refraction).
"""
from __future__ import annotations

import numpy as np

from .rawpaths import REFRACTION, RawPaths


def check_entries(lib: dict, entries) -> None:
    """Refuse transmit entries that the library does not mark as thin uniform sheets (field transmission:
    thin_sheet) or whose slab thickness differs from the real thickness (a half-space proxy for reflection)."""
    for e in entries:
        d = lib["entries"].get(e)
        if d is None:
            raise ValueError(f"transmit entry {e} is not in the material library")
        if d.get("transmission") != "thin_sheet":
            raise ValueError(f"library entry {e} is not marked 'transmission: thin_sheet'; only thin uniform sheets "
                             "may transmit (half-space walls, closed solids and reflection-fitted glazing may not)")
        if "rt_thickness_m" in d and d["rt_thickness_m"] != d.get("thickness_m"):
            raise ValueError(f"library entry {e}: slab thickness {d['rt_thickness_m']} m differs from the real "
                             f"{d.get('thickness_m')} m; transmission needs the real thickness")


def object_ids(scene, obj_entry: dict, entries, lib: dict | None = None) -> dict:
    """{Sionna object id: library entry} of the scene objects bound to one of `entries`
    (obj_entry: {object name: library entry}, as returned by rtlib.scene.load_campus). With the material
    library given, the entries are checked first (check_entries)."""
    if lib is not None:
        check_entries(lib, entries)
    entries = set(entries)
    unknown = entries - set(obj_entry.values())
    if unknown:
        raise ValueError(f"transmit_entries not bound to any object of this scene: {sorted(unknown)}")
    return {int(scene.objects[n].object_id): e for n, e in obj_entry.items() if e in entries}


def transmitted_mask(raw: RawPaths, allowed_ids) -> tuple[np.ndarray, dict]:
    """([n, p] paths to keep, statistics): valid paths with at least one refraction, all on allowed objects."""
    refr = raw.types == REFRACTION                                          # [n, p, d]
    has = refr.any(-1) & raw.valid
    on_allowed = np.isin(raw.objects, np.fromiter(allowed_ids, np.int64)) if len(allowed_ids) else np.zeros_like(refr)
    ok = np.where(refr, on_allowed, True).all(-1)
    keep = has & ok
    p = raw.path_power()
    tot = np.where(raw.valid, p, 0).sum(1)
    stats = {"allowed_object_ids": sorted(int(i) for i in allowed_ids),
             "paths_valid": int(raw.valid.sum()), "paths_with_refraction": int(has.sum()),
             "paths_kept": int(keep.sum()), "paths_dropped_other_objects": int((has & ~ok).sum()),
             "kept_power_share_of_trace_median": float(np.median(np.where(keep, p, 0).sum(1) / np.maximum(tot, 1e-300)))
             if len(tot) else 0.0}
    return keep, stats
