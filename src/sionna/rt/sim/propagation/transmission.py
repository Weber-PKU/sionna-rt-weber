"""The third pass: paths through thin sheets, such as glass panels and windows.

Sionna switches refraction on or off for the whole scene, and passes a ray straight through a surface with the loss of a
sheet as thick as its material says (ITU-R P.2040 single slab, no bending). That is right for thin, uniform sheets and
wrong for the rest:
  * a closed solid (trunk, box, planter) is two surfaces to a ray that crosses it, so it is charged two full sheets;
  * a building is an empty shell, and its walls carry a 1 m slab that is meant for their reflection. Going in and out of a
    building costs at least 35 dB in TR 38.901, which the shell does not reproduce (LESSONS 21).
The first pass therefore runs without refraction. The third runs with it and keeps only the paths that pass through
something, and only through objects that may transmit (the job's pass3.transmit_entries). None of them is in the first pass,
and refraction is linear in the field, so the passes add (LESSONS 16). Paths with a refraction and a diffuse reflection are
not modelled.
"""
from __future__ import annotations

import numpy as np

from ..data.rawpaths import REFRACTION, RawPaths


def check_entries(lib: dict, entries) -> None:
    """Refuse entries that are not marked as thin uniform sheets (transmission: thin_sheet), or whose sheet in the solver
    is not as thick as the real one (a stand-in for reflection)."""
    for e in entries:
        entry = lib["entries"].get(e)
        if entry is None:
            raise ValueError(f"transmit entry {e} is not in the material library")
        if entry.get("transmission") != "thin_sheet":
            raise ValueError(f"library entry {e} is not marked 'transmission: thin_sheet'; only thin uniform sheets "
                             "may transmit (half-space walls, closed solids and reflection-fitted glazing may not)")
        if entry.get("rt_thickness_m", entry.get("thickness_m")) != entry.get("thickness_m"):
            raise ValueError(f"library entry {e}: slab thickness {entry['rt_thickness_m']} m differs from the real "
                             f"{entry.get('thickness_m')} m; transmission needs the real thickness")


VEHICLE_PANES = ("vehicle_glass", "vehicle_film_glass", "vehicle_coated_glass")          # who lets waves through one of them lets them through all


def objects_of(scene, bodies, entries, library_version: int) -> set[int]:
    """Object ids of everything made of one of `entries`: surfaces of the scene, and parts of the moving bodies
    (world.agents.AgentObjects, or None). A material is told by its name, which build_material takes from the entry. Cars are entered through all
    their panes or through none: each weakens a path as its material says, the coated windscreen by 33 to 36 dB."""
    from .materials import load_library
    library = load_library(library_version)
    check_entries(library, entries)
    if set(entries) & set(VEHICLE_PANES):
        entries = [*entries, *(e for e in VEHICLE_PANES if e in library["entries"])]
    moving = set() if bodies is None else {int(o.object_id) for o, p in zip(bodies.objs, bodies.parts) if p["entry"] in set(entries)}
    still = {int(o.object_id) for o in scene.objects.values() if o.radio_material.name.split("~")[0] in set(entries)}
    return moving | still


def passes_through(types: np.ndarray, objects: np.ndarray, allowed_ids) -> np.ndarray:
    """Which paths [...] with interactions of these types on these objects [..., depth] belong to the third pass: those with at
    least one refraction, and every one on an allowed object."""
    refracts = types == REFRACTION
    return refracts.any(-1) & (~refracts | np.isin(objects, list(allowed_ids))).all(-1)


def transmitted_mask(raw: RawPaths, allowed_ids) -> tuple[np.ndarray, dict]:
    """(paths to keep [users, paths], statistics): the valid paths that belong to the third pass."""
    through = raw.has_type(REFRACTION) & raw.valid
    keep = passes_through(raw.types, raw.objects, allowed_ids) & raw.valid
    power = np.where(raw.valid, raw.path_power(), 0).astype(float)
    share = np.where(keep, power, 0).sum(1) / np.maximum(power.sum(1), 1e-300)
    return keep, {"allowed_object_ids": sorted(int(i) for i in allowed_ids),
                  "paths_valid": int(raw.valid.sum()), "paths_with_refraction": int(through.sum()),
                  "paths_kept": int(keep.sum()), "paths_dropped_other_objects": int((through & ~keep).sum()),
                  "kept_power_share_of_trace_median": float(np.median(share)) if len(share) else 0.0}
