"""Buildings that hold users: which ones they are, what their walls let through, their floors, and places inside.

A house is a building of the site (site.json, "wings"): a name and boxes [x0, x1, y0, y1, height]. Its outer walls are of one of two
kinds (KINDS), as in 3GPP TR 38.901, Table 7.4.3-2. The job says the kinds by name, or the share of the buildings that have
high-loss walls, which are then drawn with a seed.

A wave that enters a house is not traced through its walls. For a user inside, rays are launched and chains solved with the house out of
the scene, as if the user stood in the open at that height, and every path is then weakened by the walls it crosses and by its way
inside (propagation/walls.py). For everybody else the house stands where it is. So a launch finds as many paths to users
inside as to users outside (LESSONS 95).

    Houses.of_job(job)       the houses that a job may open, None if it opens none
    houses.at(positions)     in which of them each position lies
    houses.holding(...)      only those that hold one of these positions
    split_scene(...)         the scene's files with each house as objects of its own, which can be lifted out (engine/stage.py)
    draw_places(...)         users inside by the rule of TR 38.901
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

KINDS = ("low_loss", "high_loss")
STOREY_M = 3.0                                    # TR 38.901, Table 7.2-1: users at 3 (n - 1) + 1.5 m
DEVICE_M = 1.5                                    # height of a device above its floor, for users without a body
REACH_M = 1.0                                     # what sticks out of the outline by less belongs to the house: eaves, sills
ON_TOP_M = 7.0                                    # and what stands on it: a pitched roof, plant
FLOOR_M = 0.02                                    # height of the floor that swallows waves, just above the ground
PIECE = "-house"                                  # objects of a house are named <object>-house<its number>
NOT_OF_A_HOUSE = ("tree_wood", "asphalt_road", "concrete_ground", "lawn_ground", "street_clutter_metal")


@dataclass(frozen=True)
class House:
    name: str
    kind: str                                     # one of KINDS
    boxes: np.ndarray                             # [n, 5]: x0, x1, y0, y1, height of each wing, in metres
    storey_m: float = STOREY_M

    def floors(self) -> int:
        """Storeys of the highest wing."""
        return int(self.floors_of(self.boxes[:, 4]).max())

    def floors_of(self, height):
        return np.maximum(np.floor(np.asarray(height) / self.storey_m + 1e-9), 1).astype(int)

    def inside(self, position, floor: bool = True) -> np.ndarray:
        """[n]: which positions [n, 3] lie in one of its wings; floor=False: seen from above only."""
        p = np.asarray(position, float).reshape(-1, 3)[:, None]
        b = self.boxes[None]
        within = (p[..., 0] > b[..., 0]) & (p[..., 0] < b[..., 1]) & (p[..., 1] > b[..., 2]) & (p[..., 1] < b[..., 3])
        return (within & ((p[..., 2] < b[..., 4]) & (p[..., 2] >= 0) if floor else True)).any(1)

    def outer_walls(self, floor: int = 1) -> np.ndarray:
        """[m, 5]: x0, y0, x1, y1 of every stretch of wall of this floor that has air behind it, and the number of its wing. Air is where no wing has
        this floor, also above the roof of a lower one."""
        return self._outer_walls[int(np.clip(floor, 1, self.floors()))]

    @cached_property
    def _outer_walls(self) -> dict:
        return {floor: self._outer_walls_of(np.nonzero(self.floors_of(self.boxes[:, 4]) >= floor)[0]) for floor in range(1, self.floors() + 1)}

    def _outer_walls_of(self, wings: np.ndarray) -> np.ndarray:
        out = []
        for n in wings:
            x0, x1, y0, y1, _ = self.boxes[n]
            for side, at in enumerate((x0, x1, y0, y1)):
                low, high = (y0, y1) if side < 2 else (x0, x1)
                beyond = at + (0.5 if side % 2 else -0.5)
                free = [(low, high)]
                for m, b in zip(wings, self.boxes[wings]):
                    across, along = (b[:2], b[2:4]) if side < 2 else (b[2:4], b[:2])
                    if m != n and across[0] < beyond < across[1]:
                        free = [(p, q) for a, c in free for p, q in ((a, min(c, along[0])), (max(a, along[1]), c)) if q - p > 1e-6]
                out += [(at, p, at, q, n) if side < 2 else (p, at, q, at, n) for p, q in free]
        return np.array(out, float)

    def depth(self, position) -> np.ndarray:
        """[n]: how far these positions [n, 3] are from the nearest outer wall of their floor, seen from above."""
        p = np.asarray(position, float).reshape(-1, 3)
        out, floor = np.zeros(len(p)), self.floor_at(p)
        for n in np.unique(floor):
            q, w = p[floor == n][:, None, :2], self.outer_walls(n)[None]
            nearest = np.clip(q, np.minimum(w[..., :2], w[..., 2:4]), np.maximum(w[..., :2], w[..., 2:4]))
            out[floor == n] = np.linalg.norm(q - nearest, axis=-1).min(1)
        return out

    def floor_at(self, position) -> np.ndarray:
        """[n]: the floor that each of these positions is on, at most the top one of the wings there: what is left below the roof belongs to it."""
        p = np.asarray(position, float).reshape(-1, 3)
        b = self.boxes[None]
        here = (p[:, None, 0] >= b[..., 0]) & (p[:, None, 0] <= b[..., 1]) & (p[:, None, 1] >= b[..., 2]) & (p[:, None, 1] <= b[..., 3])
        top = np.where(here, self.floors_of(self.boxes[:, 4]), 1).max(1)
        return np.clip(np.floor(p[:, 2] / self.storey_m + 1e-9).astype(int) + 1, 1, top)

    def to_dict(self) -> dict:
        return {"name": self.name, "walls": self.kind, "boxes": self.boxes.tolist(), "storey_m": self.storey_m, "floors": self.floors()}


class Houses:
    """Some houses of a site, in a fixed order."""

    def __init__(self, houses: list[House]):
        self.houses = list(houses)

    def __len__(self) -> int:
        return len(self.houses)

    def __getitem__(self, k: int) -> House:
        return self.houses[k]

    @classmethod
    def of_job(cls, job) -> "Houses | None":
        """All buildings of the job's site with the walls that its "buildings" gives them; None if the job has no such field."""
        if job["buildings"] is None:
            return None
        from ..data.site import site_footprints
        wings = [] if job["scene.file"] else site_footprints(job["scene.version"], job.root, job.site())["wings"]
        return cls.of_outlines(wings, job["buildings.high_loss_share"], job["buildings.walls"], job["buildings.seed"], job["buildings.storey_m"])

    @classmethod
    def of_outlines(cls, wings: list, high_loss_share: float = 0.5, walls: dict | None = None, seed: int = 0, storey_m: float = STOREY_M) -> "Houses":
        """wings: as site.json has them. walls: {name of a building: kind}. Of the others the share high_loss_share has high-loss walls,
        to the nearest whole building; the seed says which."""
        walls, names = dict(walls or {}), [w[0] for w in wings]
        unknown = [n for n in walls if n not in names] + [k for k in walls.values() if k not in KINDS]
        if unknown:
            raise ValueError(f"there is no {', '.join(map(str, unknown))}: the buildings are {', '.join(names) or 'none'}, and their walls {' or '.join(KINDS)}")
        free = [n for n in names if n not in walls]
        order = np.random.default_rng(seed).permutation(len(free))
        high = {free[i] for i in order[:round(high_loss_share * len(free))]}
        return cls([House(n, walls.get(n, KINDS[n in high]), np.array([b[:5] for b in boxes], float), storey_m) for n, _, boxes in wings])

    @classmethod
    def of_dicts(cls, stored: list[dict]) -> "Houses":
        return cls([House(h["name"], h["walls"], np.array(h["boxes"], float), h["storey_m"]) for h in stored])

    def to_dicts(self) -> list[dict]:
        return [h.to_dict() for h in self.houses]

    def at(self, position) -> np.ndarray:
        """[n]: the house that each position [n, 3] lies in, -1 where it lies in none."""
        position = np.asarray(position, float).reshape(-1, 3)
        out = np.full(len(position), -1)
        for k, h in reversed(list(enumerate(self.houses))):
            out[h.inside(position)] = k
        return out

    def holding(self, position, reach_m=0.0) -> "Houses":
        """The houses in which at least one of these positions [n, 3] lies, or could lie if it were off by reach_m (one number or [n])."""
        p, reach = np.asarray(position, float).reshape(-1, 3), np.broadcast_to(np.asarray(reach_m, float), len(np.asarray(position, float).reshape(-1, 3)))
        near = lambda b: ((p[:, 0] > b[0] - reach) & (p[:, 0] < b[1] + reach) & (p[:, 1] > b[2] - reach) & (p[:, 1] < b[3] + reach) & (p[:, 2] < b[4] + reach) & (p[:, 2] >= -reach)).any()
        return Houses([h for h in self.houses if any(near(b) for b in h.boxes)])

    def named(self, name: str) -> House:
        """The house of this name, or the only one whose name holds this text."""
        found = [h for h in self.houses if h.name == name] or [h for h in self.houses if name.casefold() in h.name.casefold()]
        if len(found) != 1:
            raise ValueError(f"{'no building is' if not found else 'several buildings are'} called {name!r}: the site has {', '.join(h.name for h in self.houses) or 'none'}")
        return found[0]

    def place(self, building: str, floor: int, xy, height_m: float = 0.0) -> list[float]:
        """The point [x, y, z] so far above a floor (1: the ground floor) of a building."""
        h = self.named(building)
        p = [float(xy[0]), float(xy[1]), (int(floor) - 1) * h.storey_m + float(height_m)]
        wing = [b for b in h.boxes if b[0] < p[0] < b[1] and b[2] < p[1] < b[3]]
        if not wing:
            raise ValueError(f"({p[0]:g}, {p[1]:g}) is not inside {h.name}, whose parts reach from " + ", ".join(f"x {b[0]:g} to {b[1]:g}, y {b[2]:g} to {b[3]:g}" for b in h.boxes))
        top = int(h.floors_of(max(b[4] for b in wing)))
        if not 1 <= int(floor) <= top:
            raise ValueError(f"{h.name} has the floors 1 to {top} there, not {floor}")
        return p


# ------------------------------------------------------------------------------------------ users by the rule of TR 38.901
def draw_places(houses: Houses, count: int, rng, height_m: float = DEVICE_M, clear_m: float = 0.3) -> list[dict]:
    """`count` places inside: [{building, floor, position [x, y, z], depth_m}]. The building and the wall that a user is near are drawn with the
    length of the outer walls as weight. The depth behind this wall is the smaller of two uniform draws from 0 to 25 m (clause 7.4.3.1), the
    number of storeys uniform from 4 to 8, and the floor uniform among them (Table 7.2-1). Depth and storeys that the building does not have are
    drawn again. clear_m: least distance to every outer wall."""
    walls = [(k, *w) for k, h in enumerate(houses.houses) for w in h.outer_walls()]
    if not walls:
        raise ValueError("the site has no buildings to put users into")
    length = np.array([abs(w[3] - w[1]) + abs(w[4] - w[2]) for w in walls])
    out = []
    while len(out) < count:
        k, ax, ay, bx, by, wing = walls[rng.choice(len(walls), p=length / length.sum())]
        house = houses[k]
        box, along_y = house.boxes[int(wing)], ax == bx
        depth, floors = min(rng.uniform(0, 25), rng.uniform(0, 25)), min(int(rng.integers(4, 9)), int(house.floors_of(box[4])))
        x0, x1, y0, y1, _ = box
        along = rng.uniform(ay, by) if along_y else rng.uniform(ax, bx)
        p = (ax + (depth if ax == x0 else -depth), along) if along_y else (along, ay + (depth if ay == y0 else -depth))
        half = (x1 - x0 if along_y else y1 - y0) / 2
        away = min(p[0] - x0, x1 - p[0], p[1] - y0, y1 - p[1])
        if depth > half or away < clear_m:
            continue
        floor = int(rng.integers(1, floors + 1))
        out.append({"building": house.name, "floor": floor, "position": houses.place(house.name, floor, p, height_m), "depth_m": float(depth)})
    return out


# ------------------------------------------------------------------------------------------ the scene, with the houses as objects of their own
def split_scene(xml, houses: Houses, folder) -> Path:
    """Writes the scene of the file `xml` into `folder`, with what belongs to each house taken out of its meshes and made objects of its own.
    Returns the new scene file; piece_of() tells the objects of a house by their names. The same triangles with the same materials stand in the
    same places, and one object is new: a floor on the ground of every house that swallows what meets it. As long as the house stands nothing
    gets there. When it is out of the scene, no path to an upper floor can be reflected by the ground below it."""
    from .mesh import read_ply, write_ply
    xml, folder = Path(xml), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tree = ElementTree.parse(xml)
    root, found = tree.getroot(), set()
    materials = {m.get("id"): m for m in root.findall("bsdf")}
    for shape in root.findall("shape"):
        file = next((s for s in shape.findall("string") if s.get("name") == "filename"), None)
        ref = shape.find("ref")
        if shape.get("type") != "ply" or file is None or ref is None or shape.find("transform") is not None:
            raise ValueError(f"{xml}: the shape {shape.get('id')} is no plain PLY mesh with one material, so the buildings cannot be told apart")
        vertices, faces = read_ply(xml.parent / file.get("value"))
        owner = _owners(vertices[faces], houses) if ref.get("id").removeprefix("mat-placeholder-") not in NOT_OF_A_HOUSE else np.full(len(faces), -1)
        stem = Path(file.get("value")).stem
        for k in np.unique(owner):
            corners, index = np.unique(faces[owner == k], return_inverse=True)
            name = stem if k < 0 else f"{stem}{PIECE}{k}"
            write_ply(folder / f"{name}.ply", vertices[corners], index.reshape(-1, 3))
            if k < 0:
                file.set("value", f"{name}.ply")
                continue
            # A material of its own keeps the loader from joining the pieces again; what follows "~" is left out when it is looked up
            piece, stuff = (ElementTree.fromstring(ElementTree.tostring(e)) for e in (shape, materials[ref.get("id")]))
            piece.set("id", f"{shape.get('id')}{PIECE}{k}")
            stuff.set("id", f"{ref.get('id')}~{k}")
            piece.find("ref").set("id", stuff.get("id"))
            next(s for s in piece.findall("string") if s.get("name") == "filename").set("value", f"{name}.ply")
            root.extend([stuff, piece])
            found.add(int(k))
        if (owner >= 0).all():
            root.remove(shape)
    empty = [h.name for k, h in enumerate(houses.houses) if k not in found]
    if empty:
        raise ValueError(f"{xml} has no walls at the outline of {', '.join(empty)}")
    floors = [([b[0] + 0.05, b[2] + 0.05], [b[1] - 0.05, b[3] - 0.05]) for h in houses.houses for b in h.boxes]
    corners = np.array([[x, y, FLOOR_M] for (x0, y0), (x1, y1) in floors for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    write_ply(folder / "floor_of_houses.ply", corners, np.array([[4 * k, 4 * k + i, 4 * k + i + 1] for k in range(len(floors)) for i in (1, 2)]))
    root.extend([ElementTree.fromstring(text) for text in (
        '<bsdf type="itu-radio-material" id="mat-placeholder-floor_absorber"><string name="type" value="concrete"/></bsdf>',
        '<shape type="ply" id="mesh-floor-of-houses"><string name="filename" value="floor_of_houses.ply"/><boolean name="face_normals" value="true"/>'
        '<ref id="mat-placeholder-floor_absorber" name="bsdf"/></shape>')])
    tree.write(folder / xml.name, encoding="utf-8")
    return folder / xml.name


def _owners(triangles: np.ndarray, houses: Houses) -> np.ndarray:
    """[F]: the house that each triangle [F, 3, 3] belongs to, -1 for none: the one whose outline it leaves by the least, up to REACH_M."""
    best, owner = np.full(len(triangles), REACH_M), np.full(len(triangles), -1)
    x, y, z = np.moveaxis(triangles, 2, 0)
    for k, h in enumerate(houses.houses):
        for x0, x1, y0, y1, height in h.boxes:
            out = np.maximum(np.maximum(x0 - x, x - x1), np.maximum(y0 - y, y - y1)).max(1).clip(min=0)
            ours = (out < best) & (z.max(1) > 0.02) & (z.max(1) < height + ON_TOP_M)
            best[ours], owner[ours] = out[ours], k
    return owner


def piece_of(name: str) -> int:
    """Which house the object of this name in a split scene belongs to, -1 for none."""
    head, _, number = name.rpartition(PIECE)
    return int(number) if head and number.isdigit() else -1
