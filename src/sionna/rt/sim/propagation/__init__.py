"""What surfaces and bodies do to a path, beyond the ray tracing itself.

    materials.py     the library of radio materials, and giving its entries to a scene
    transmission.py  which paths may pass through glass (the third pass)
    blockage.py      bodies that shade a path smoothly instead of cutting it
    foliage.py       tree crowns that weaken the paths which cross them
    walls.py         outer walls that weaken the paths to users inside buildings
    library/         the material library

A path modifier weakens solved paths. It has a name, describe() for run.json, save(folder) for what an export needs to repeat
it, and factor(points, count, t_ms): the amplitude factor of every path, from its corners. The engine multiplies the
coefficients by the factors of all modifiers of a run. Shading by bodies is not among them, because it also decides whether the
bodies stand in the scene while a path is solved, which is the engine's business.
"""
from __future__ import annotations

from pathlib import Path

FOLDER = "propagation"                            # in a run: what its modifiers need


def make_modifiers(job, scene=None, world=None, houses=None) -> list:
    """The path modifiers that a job (sim.data.jobspec.Job) asks for; none for most jobs. houses: the buildings that hold its users
    (world.houses.Houses), None if there are none."""
    out = []
    if job["foliage"]:
        from .foliage import Crowns
        out.append(Crowns.of_job(job))
    if houses:
        from .walls import Walls
        out.append(Walls(houses, job["system.carrier_hz"], job["buildings.seed"], job["buildings.spread"]))
    return out


def save_modifiers(modifiers: list, run_folder) -> None:
    """Put what the modifiers need into the run, for modifiers_of_run()."""
    for m in modifiers:
        m.save(Path(run_folder) / FOLDER)


def modifiers_of_run(run_folder, scene=None) -> list:
    """The path modifiers of a finished run, from its own folder alone."""
    folder, out = Path(run_folder) / FOLDER, []
    if (folder / "foliage.json").exists():
        from .foliage import Crowns
        out.append(Crowns.of_run(folder))
    if (folder / "buildings.json").exists():
        from .walls import Walls
        out.append(Walls.of_run(folder))
    return out


def transmitting_ids(job, scene, world_objects=None) -> set[int]:
    """Object ids that a path of the third pass may go through: the objects made of the job's pass3.transmit_entries, those of
    the scene and those of the moving bodies (world_objects: world.agents.AgentObjects)."""
    from .transmission import objects_of
    return objects_of(scene, world_objects, job["pass3.transmit_entries"] or [], job["library_version"])
