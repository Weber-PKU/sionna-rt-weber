"""Simulates how much of a wave a car keeps from the user inside, over the direction it comes from. Needs a GPU, a minute per car.

    python -m sionna.rt.sim.world.bodies.measure            all cars with a place for a user; writes loss.json
    python -m sionna.rt.sim.world.bodies.measure suv        only this one

The car stands alone in free space and stations lie 60 m away all around it. The loss is the power of all paths to the device, summed without
their phases, against the direct path without the car. Paths are those of a run: straight or reflected ones, up to one
diffraction, and through glass that may transmit. Rays start at the device, whose chains hold in both directions.

loss.json: {car: {"elevation_deg": [E], "azimuth_deg": [A] (0: from the front, 90: from the left), "loss_db": [E][A], "mean_db", "sd_db",
"device_m", "carrier_hz", "sha256": {part: checksum of its mesh}}}. A direction without any path has null, and counts as DARK_DB in mean and sd.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from ..agents import AgentObjects
from ..generated import assets_folder

CARRIER_HZ, AWAY_M, DARK_DB = 3.5e9, 60.0, 30.0
ELEVATION_DEG, AZIMUTH_DEG = (0, 2, 5, 10, 15, 20, 30), tuple(range(0, 360, 5))
RAYS, DEPTH, AT_ONCE = 10_000_000, 5, 72


def measure(name: str, device=None, glass=("vehicle_glass",), overrides: dict | None = None) -> dict:
    """The record of a car in loss.json. device: another place for the device; overrides: other values for entries of the material library."""
    import sionna.rt as rt

    from ...data.rawpaths import RawPaths
    from ...propagation.materials import load_library
    from ...propagation.transmission import objects_of
    folder = assets_folder()
    listed = json.loads((folder / "assets.json").read_text(encoding="utf-8"))
    asset, library = listed["assets"][name], load_library(listed["library_version"])
    for entry, values in (overrides or {}).items():
        library["entries"][entry] = {**library["entries"][entry], **values}
    device = np.array(asset["ue_mount_m"] if device is None else device, float)
    scene = rt.load_scene()
    scene.frequency = CARRIER_HZ
    parts = [dict(agent=0, part=p["name"], name=f"agent0__{p['name']}", entry=p["material"], ply=str(folder / p["ply"])) for p in asset["parts"]]
    body = AgentObjects(scene, parts, library, CARRIER_HZ)
    allowed = list(objects_of(scene, body, glass, listed["library_version"]))
    scene.tx_array = scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="VH")
    scene.add(rt.Transmitter("device", position=device.tolist()))
    up, around = (v.ravel() for v in np.meshgrid(np.radians(ELEVATION_DEG), np.radians(AZIMUTH_DEG), indexing="ij"))
    away = device + AWAY_M * np.stack([np.cos(around) * np.cos(up), np.sin(around) * np.cos(up), np.sin(up)], 1)
    solver, power = rt.PathSolver(), []
    for first in range(0, len(away), AT_ONCE):
        for receiver in list(scene.receivers):
            scene.remove(receiver)
        for i, p in enumerate(away[first:first + AT_ONCE]):
            scene.add(rt.Receiver(f"from{i}", position=p.tolist()))
        found = RawPaths.from_sionna(solver(scene, max_depth=DEPTH, samples_per_src=RAYS, max_num_paths_per_src=2_000_000, synthetic_array=True, los=True, specular_reflection=True,
                                            diffuse_reflection=False, refraction=True, diffraction=True, edge_diffraction=False, diffraction_lit_region=True, seed=1))
        found = found.each_once()[0]
        through = (found.types != 4) | np.isin(found.objects, allowed)                      # 4: a refraction
        power.append(np.where(found.valid & through.all(-1), found.path_power(), 0).sum(1))
    free = 2 * (299792458 / CARRIER_HZ / (4 * np.pi * AWAY_M)) ** 2                          # of both polarisations
    share = np.concatenate(power).reshape(len(ELEVATION_DEG), -1) / free
    loss = np.where(share > 10 ** (-DARK_DB / 10), -10 * np.log10(np.maximum(share, 1e-12)), np.inf)
    counted = np.minimum(loss, DARK_DB)
    return {"elevation_deg": list(ELEVATION_DEG), "azimuth_deg": list(AZIMUTH_DEG), "loss_db": [[None if np.isinf(v) else round(float(v), 1) for v in row] for row in loss],
            "mean_db": round(float(counted.mean()), 1), "sd_db": round(float(counted.std()), 1), "device_m": device.tolist(), "carrier_hz": CARRIER_HZ,
            "sha256": {p["name"]: p["sha256"] for p in asset["parts"]}}


def main(names: list[str]) -> None:
    folder = assets_folder()
    assets, file = json.loads((folder / "assets.json").read_text(encoding="utf-8"))["assets"], folder / "loss.json"
    kept = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    for name in names or [k for k, a in assets.items() if "ue_mount_m" in a]:
        kept[name] = measure(name)
        print(f"{name}: {kept[name]['mean_db']} dB in the mean over all directions, spread {kept[name]['sd_db']} dB", flush=True)
    file.write_text("{\n" + ",\n".join(f'"{k}": {json.dumps(v)}' for k, v in kept.items()) + "\n}\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
