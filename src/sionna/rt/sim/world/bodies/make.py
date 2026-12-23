"""Makes the bodies in this folder: closed meshes of a person, a bicycle with its rider, and cars, and assets.json.

    python -s -m sionna.rt.sim.world.bodies.make          (SciPy, no Mitsuba beyond the import)

Each part is one PLY file with one material of the library. In metres; origin on the ground at the footprint's centre,
+x forward, +z up. README.md gives the sources of the dimensions.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from ...propagation.materials import load_library
from ..mesh import read_ply, write_ply

HERE = Path(__file__).resolve().parent
LIBRARY_VERSION = 3


# ------------------------------------------------------------------------------------------ shapes: (vertices, triangles)
def solid(points):
    """The convex hull of the points, all faces pointing outwards."""
    v = np.array(points, float)
    hull = ConvexHull(v)
    f = hull.simplices.copy()
    a, b, c = v[f].transpose(1, 0, 2)
    inwards = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
    f[inwards] = f[inwards, ::-1]
    used, index = np.unique(f.ravel(), return_inverse=True)
    return v[used], index.reshape(-1, 3)


def rectangle(x, y, z, length, width):
    return [[x + i * length / 2, y + j * width / 2, z] for i in [-1, 1] for j in [-1, 1]]


def torso(z0, z1, x0=0, x1=0, y=0):
    """An upright or leaning body with an elliptic section of twelve sides."""
    return solid([[x + 0.109 * np.cos(a), y + 0.2245 * np.sin(a), z] for z, x in [(z0, x0), (z1, x1)] for a in np.arange(12) * np.pi / 6])


def bar(p, q, y=0, r=0.023):
    """A square bar from p to q, both (x, z), at the offset y."""
    d = np.subtract(q, p)
    n = d[::-1] * [-1, 1] * r / np.linalg.norm(d)
    return solid([[x + s * n[0], y + t * r, z + s * n[1]] for x, z in [p, q] for s in [-1, 1] for t in [-1, 1]])


def pillar(low, high, length, width=0.05):
    """A window pillar between two points (x, y, z)."""
    return solid([[x + i * length / 2, y + j * width / 2, z] for x, y, z in (low, high) for i in [-1, 1] for j in [-1, 1]])


def block(x0, x1, y0, y1, z0, z1):
    return solid([[x, y, z] for x in (x0, x1) for y in sorted((y0, y1)) for z in (z0, z1)])


def pane(*corners):
    """A sheet of glass with these four corners, in order around it."""
    return np.array(corners, float), np.array([[0, 1, 2], [0, 2, 3]])


# Cars with a cabin that a user can sit in. In metres, x forward from the middle of the car, z up from the ground:
#   size       length, width, height                      floor     top of the closed underbody
#   sill       lower edge of the windows                  screen    x of the windscreen at its foot and at the roof
#   rear       the same of the rear window                posts     length of the front, middle and rear pillars
#   lean       how far the windows lean in at the roof    seat      x and height of the hip of the people on the front seats
CARS = {
    "saloon": dict(size=(4.63, 1.78, 1.435), floor=0.33, sill=0.90, screen=(1.38, 0.45), rear=(-1.90, -1.10), posts=(0.08, 0.12, 0.30), lean=0.09, seat=(0.0, 0.52)),
    "suv": dict(size=(4.51, 1.84, 1.675), floor=0.40, sill=1.08, screen=(1.25, 0.40), rear=(-2.10, -1.80), posts=(0.09, 0.12, 0.30), lean=0.08, seat=(-0.05, 0.72)),
    "van": dict(size=(4.90, 1.90, 1.97), floor=0.45, sill=1.15, screen=(2.00, 1.15), rear=(-2.35, -2.25), posts=(0.09, 0.12, 0.25), lean=0.06, seat=(0.75, 0.87)),
}
GAP = 0.004                                       # between parts, so that no two faces coincide
PHONE_M = (0.33, -0.37, 0.30)                     # from the hip of the right front passenger: held low, over the lap


def phone_in(car: dict) -> tuple:
    """Where the device of a user in this car sits, forward, left and up from the ground below the middle of the car."""
    (x, hip), (dx, y, dz) = car["seat"], PHONE_M
    return round(x + dx, 3), y, round(hip + dz, 3)


def cabin_car(car: dict) -> dict:
    """The parts of a car: {name: (material, solids)}. A shell of steel with a closed underbody, doors, bonnet, boot, roof, pillars and the frames of
    the front seats; a coated windscreen; side and rear windows with a film against the sun; driver and passenger."""
    (length, width, height), sill, (hip_x, hip_z) = car["size"], car["sill"], car["seat"]
    half, front, back, top = width / 2, car["screen"], car["rear"], height - 0.075
    foot, head = half - 0.06, half - 0.06 - car["lean"]                                    # y of the pillars below and above
    low, high = sill + GAP, top
    shell = [block(-length / 2, length / 2, -half, half, 0, car["floor"]),
             block(front[0], length / 2 - 0.03, -half, half, car["floor"] + GAP, sill), block(-length / 2 + 0.03, back[0], -half, half, car["floor"] + GAP, sill),
             block(back[1], front[1], -head - 0.03, head + 0.03, top + GAP, height)]
    glass = [pane((back[0] + 0.005, -foot, low), (back[0] + 0.005, foot, low), (back[1] - 0.01, head, high), (back[1] - 0.01, -head, high))]
    a, b, c = car["posts"]
    for side in (1, -1):
        shell += [block(back[0] + GAP, front[0] - GAP, side * half, side * (half - 0.10), car["floor"] + GAP, sill),
                  pillar((front[0] - 0.06, side * foot, low), (front[1] - 0.05, side * head, high), a),
                  pillar((hip_x - 0.18, side * foot, low), (hip_x - 0.23, side * head, high), b),
                  pillar((back[0] + c / 2 + 0.03, side * foot, low), (back[1] + c / 2, side * head, high), c)]
        glass.append(pane((back[0] + 0.01, side * (foot + 0.035), low), (front[0] - 0.01, side * (foot + 0.035), low),
                          (front[1], side * (head + 0.035), high), (back[1], side * (head + 0.035), high)))
        shell += [block(hip_x - 0.32, hip_x - 0.29, side * 0.37 + dy - 0.015, side * 0.37 + dy + 0.015, car["floor"] + GAP, hip_z + 0.55) for dy in (-0.2, 0.2)]
    screen = pane((front[0] - 0.005, -foot, low), (front[0] - 0.005, foot, low), (front[1] + 0.01, head, high), (front[1] + 0.01, -head, high))
    people = [torso(hip_z, hip_z + 0.80, hip_x, hip_x - 0.05, y) for y in (-0.37, 0.37)]
    return {"shell": ("vehicle_metal", shell), "windscreen": ("vehicle_coated_glass", [screen]), "windows": ("vehicle_film_glass", glass), "people": ("human_tissue", people)}


def rim(x):
    """A wheel's rim and tyre: a ring of sixteen segments around the axle at (x, 0.325)."""
    ring = [(0.325, -0.023), (0.325, 0.023), (0.279, 0.023), (0.279, -0.023)]
    v = [[x + r * np.cos(a), y, 0.325 + r * np.sin(a)] for a in np.arange(16) * np.pi / 8 for r, y in ring]
    f = []
    for i in range(16):
        for j in range(4):
            a, b = i * 4 + j, i * 4 + (j + 1) % 4
            c, d = (b + 4) % 64, (a + 4) % 64
            f += [[a, b, c], [c, d, a]]
    return np.array(v), np.array(f)


def join(parts):
    v, f = [], []
    for vertices, faces in parts:
        f.extend(faces + len(v))
        v.extend(vertices)
    return np.asarray(v), np.asarray(f)


# ------------------------------------------------------------------------------------------ checks
def check_closed(v, f) -> None:
    """Every edge joins two faces of opposite sense, no face is degenerate, and the faces point outwards."""
    assert set(f.flatten()) == set(range(len(v))) and len(np.unique(v, axis=0)) == len(v)
    edges = Counter((i, j) for face in f for i, j in zip(face, np.roll(face, -1)))
    assert all(k == 1 and edges[j, i] == 1 for (i, j), k in edges.items())
    a, b, c = v[f].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    assert np.min(np.linalg.norm(n, axis=1)) > 1e-9 and np.sum(a * n) > 0


def check_apart(v, f) -> None:
    """No two triangles touch, except those that share a vertex (separating axes, in-plane axes included)."""
    tri = v[f]
    lo, hi = tri.min(1), tri.max(1)
    i, j = np.where(np.triu((hi[:, None] >= lo).all(2) & (lo[:, None] <= hi).all(2), 1))
    strangers = ~(f[i, :, None] == f[j, None, :]).any((1, 2))
    i, j = i[strangers], j[strangers]
    if not len(i):
        return
    a, b = tri[i], tri[j]
    u, w = a - np.roll(a, 1, 1), b - np.roll(b, 1, 1)
    n, m = np.cross(u[:, :1], u[:, 1:2]), np.cross(w[:, :1], w[:, 1:2])
    axes = np.concatenate([n, m, np.cross(u, n), np.cross(w, m), np.cross(u[:, :, None], w[:, None, :]).reshape(len(a), 9, 3)], 1)
    pa, pb = a @ axes.transpose(0, 2, 1), b @ axes.transpose(0, 2, 1)
    gap = np.maximum(pa.min(1) - pb.max(1), pb.min(1) - pa.max(1))
    touch = ~(gap > 1e-10 * np.linalg.norm(axes, axis=2)).any(1)
    assert not touch.any(), np.stack([i[touch], j[touch]], axis=1)


# ------------------------------------------------------------------------------------------ files
def size(v) -> dict:
    return dict(dimensions_m=np.ptp(v, 0).round(6).tolist(), aabb_center_m=((v.min(0) + v.max(0)) / 2).round(6).tolist())


def part(folder: Path, name: str, material: str, solids, closed: bool = True) -> dict:
    """Write one part and check it as it is stored, in single precision. closed: False for sheets of glass."""
    data = write_ply(folder / f"{name}.ply", *join(solids))
    v, f = read_ply(folder / f"{name}.ply")
    if closed:
        for one in solids:
            check_closed(one[0].astype("f").astype(float), one[1])
        check_closed(v, f)
    return dict(name=name, material=material, ply=f"{name}.ply", triangles=len(f), **size(v), sha256=hashlib.sha256(data).hexdigest())


def asset(folder: Path, key: str, kind: str, parts: list) -> dict:
    v, f = join([read_ply(folder / p["ply"]) for p in parts])
    check_apart(v, f)
    return {"id": key, "class": kind, "parts": parts, "triangles": len(f), **size(v)}


def make(folder: Path = HERE) -> dict:
    """Write all parts and assets.json into `folder`; returns the content of assets.json."""
    body = part(folder, "body", "human_tissue", [torso(0, 1.687)])
    legs = [solid(rectangle(-0.07, y, 0.23, 0.12, 0.115) + rectangle(0.189, y, 0.59, 0.14, 0.115) + rectangle(-0.13, y, 0.82, 0.14, 0.115))
            for y in [-0.14, 0.14]]
    rider = part(folder, "rider", "human_tissue", [torso(0.83, 1.63, -0.15, 0.07), *legs])
    cycle = part(folder, "cycle", "vehicle_metal", [
        rim(-0.55), rim(0.55), bar((-0.55, 0.325), (-0.24, 0.81), 0.052), bar((-0.55, 0.325), (-0.13, 0.33), -0.052),
        bar((-0.13, 0.33), (-0.24, 0.81)), bar((-0.09, 0.37), (0.32, 0.72), -0.052), bar((-0.18, 0.79), (0.33, 0.74)),
        bar((0.55, 0.325), (0.30, 0.95), 0.052), solid(rectangle(0.30, 0, 0.968, 0.044, 0.56) + rectangle(0.30, 0, 1.012, 0.044, 0.56))])
    shell = part(folder, "shell", "vehicle_metal", [
        solid(rectangle(0, 0, 0, 4.25, 1.64) + rectangle(0, 0, 0.28, 4.63, 1.78) + rectangle(0, 0, 0.72, 4.63, 1.78) + rectangle(-0.12, 0, 0.86, 3.50, 1.70)),
        solid(rectangle(-0.2, 0, 1.36, 2.10, 1.48) + rectangle(-0.2, 0, 1.435, 1.94, 1.42))])
    windows = part(folder, "windows", "vehicle_glass", [solid(rectangle(-0.12, 0, 0.861, 3.48, 1.69) + rectangle(-0.2, 0, 1.359, 2.10, 1.48))])
    cabin = part(folder, "cabin", "vehicle_absorber", [solid(rectangle(-0.12, 0, 0.911, 3.10, 1.54) + rectangle(-0.2, 0, 1.309, 1.96, 1.36))])
    cars = {name: [part(folder, f"{name}_{what}", material, solids, closed=what not in ("windscreen", "windows")) for what, (material, solids) in cabin_car(car).items()]
            for name, car in CARS.items()}
    entries = load_library(LIBRARY_VERSION)["entries"]
    assert all(p["material"] in entries for p in (body, rider, cycle, shell, windows, cabin, *sum(cars.values(), [])))
    assets = [("adult", "pedestrian", [body]), ("rider", "cyclist", [rider]), ("bicycle", "cyclist", [rider, cycle]),
              *((name, "car", parts) for name, parts in cars.items()), ("car_glass", "car", [shell, windows]), ("car_absorber", "car", [shell, windows, cabin]),
              ("car_metal", "car", [shell, dict(windows, material="vehicle_metal")])]
    made = {key: asset(folder, key, kind, parts) for key, kind, parts in assets}
    for name, car in CARS.items():
        made[name]["ue_mount_m"] = list(phone_in(car))
    doc = dict(version=1, library_version=LIBRARY_VERSION, assets=made)
    (folder / "assets.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


if __name__ == "__main__":
    for key, a in make()["assets"].items():
        print(key, a["triangles"], "triangles", a["dimensions_m"])
