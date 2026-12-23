"""Tree crowns that weaken the paths which cross them.

A crown is an ellipsoid. A path loses `db_per_m` for every metre it runs inside crowns, up to `max_db`:

    loss = min(db_per_m * metres in crowns, max_db)

This is the form that ITU-R P.833-10 gives for a single tree (eq. 7). Where crowns overlap, a metre counts once. The limit
stands for the waves that go around a crown, which the ray tracer does not follow. There are no leaves in the mesh: a leaf is
about as long as the wave at 3.5 GHz, and a closed shell around the crown would reflect.

Measured loss per metre of crown, for single trees and rows of street trees:

    GHz        dB per m           trees                                    source
    0.87       1.3 (0.7 - 3.2)    8 species in leaf                        Goldhirsh and Vogel 1998, Table 2-1
    1.6        1.2 (0.7 - 2.0)    13 species                               Cavdar et al. 1994, in the same handbook, Table 2-2
    1.6        1.3 / 1.1          pecan in leaf / bare                     Vogel and Goldhirsh, in the same handbook, Table 2-3
    3.5        1.7                a mature tree in leaf, 0.79 f^0.61       Benzair et al. 1991, in the same handbook, eq. 2-8
    6 - 7      1.3 (0.9 - 1.7)    a street, crowns as ellipses, to 28 m    arXiv 2412.17864, Table II
    17 - 18    1.8 (1.1 - 2.5)    the same street                          the same

Between 0.8 and 7 GHz the averages lie close together, so one value serves the band: 1.3 dB/m in leaf. Bare branches still take
1.1 dB/m; P.833-10 says that leaves add about 20 % near 1 GHz, and a wood in England lost as much in winter as in summer at
3.6 GHz. The usual formulas for woods fit single crowns badly. For 6.6 m of crown at 3.5 GHz, P.833-10 eq. (4) (pine wood, slant
path) gives about 11 dB and hardly less for one metre, and Weissberger's formula gives 4 dB; this model gives 8.6 dB.

Not covered: a crown also scatters part of what it takes into other directions, spread by some 5 ns (P.833-10, Table 14). The
model keeps one weakened path instead, so behind a crown the real channel fades more than this one.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

DB_PER_M = {"leaf": 1.3, "bare": 1.1}             # by season
MAX_DB = 20.0
BAND_HZ = (0.8e9, 7e9)                            # where DB_PER_M holds
CHUNK = 30_000_000                                # segment-crown pairs per step


@dataclass
class Crowns:
    """The path modifier. center, radii [K, 3]: the ellipsoids, axes along x, y and z, in metres."""
    center: np.ndarray
    radii: np.ndarray
    db_per_m: float = DB_PER_M["leaf"]
    max_db: float = MAX_DB
    season: str = "leaf"
    source: str = ""                              # where the crowns come from
    name: str = field(default="foliage", init=False)

    def __post_init__(self):
        self.center, self.radii = (np.asarray(v, float).reshape(-1, 3) for v in (self.center, self.radii))
        if not (self.radii > 0).all():
            raise ValueError("the radii of a crown must be positive")

    # ------------------------------------------------------------------------------------------ making one
    @classmethod
    def of_job(cls, job) -> "Crowns":
        """From the job's "foliage": {model: "crowns", season, db_per_m, max_db, crowns}."""
        given = dict(job["foliage"])
        model, season = given.pop("model", None), given.pop("season", "leaf")
        if model != "crowns" or season not in DB_PER_M:
            raise ValueError(f'foliage needs model "crowns" and season {" or ".join(DB_PER_M)}, not {model!r} and {season!r}')
        file, rate, limit = given.pop("crowns", None), given.pop("db_per_m", None), given.pop("max_db", None)
        if given:
            raise ValueError(f"foliage does not know {', '.join(given)}")
        if rate is None and not BAND_HZ[0] <= job["system.carrier_hz"] <= BAND_HZ[1]:
            raise ValueError(f"foliage.db_per_m must be given for {job['system.carrier_hz'] / 1e9:g} GHz: the default holds from "
                             f"{BAND_HZ[0] / 1e9:g} to {BAND_HZ[1] / 1e9:g} GHz")
        path, source = _crowns_of_job(job, file)
        center, radii = read_crowns(path)
        return cls(center, radii, DB_PER_M[season] if rate is None else float(rate), MAX_DB if limit is None else float(limit), season, source)

    @classmethod
    def of_run(cls, folder) -> "Crowns":
        """From the copy that save() put into a run."""
        kept = json.loads((Path(folder) / "foliage.json").read_text(encoding="utf-8"))
        return cls(**{k: kept[k] for k in ("center", "radii", "db_per_m", "max_db", "season", "source")})

    def save(self, folder) -> None:
        """Everything the modifier needs, as foliage.json."""
        Path(folder).mkdir(parents=True, exist_ok=True)
        content = {**asdict(self), "center": self.center.round(3).tolist(), "radii": self.radii.round(3).tolist()}
        (Path(folder) / "foliage.json").write_text(json.dumps(content), encoding="utf-8")

    def describe(self) -> dict:
        return {"name": self.name, "model": "crowns", "season": self.season, "db_per_m": self.db_per_m, "max_db": self.max_db,
                "crowns": len(self.center), "source": self.source}

    # ------------------------------------------------------------------------------------------ using it
    def factor(self, points: np.ndarray, count: np.ndarray, t_ms=None) -> np.ndarray:
        """Amplitude factor [P] of each path. points [P, S + 1, 3], count [P]: as propagation.blockage.corners makes them."""
        return 10 ** (-np.minimum(self.db_per_m * self.metres_inside(points, count), self.max_db) / 20)

    def metres_inside(self, points: np.ndarray, count: np.ndarray, device: str | None = None) -> np.ndarray:
        """[P]: the length of each path inside crowns; where crowns overlap, a metre counts once."""
        import torch

        from .blockage import segments
        if not len(points) or not len(self.center):
            return np.zeros(len(points))
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        start, end, path = segments(torch, points, count, device)
        low, high = (self.center[:, 2] - self.radii[:, 2]).min(), (self.center[:, 2] + self.radii[:, 2]).max()
        level = (torch.maximum(start[:, 2], end[:, 2]) > low) & (torch.minimum(start[:, 2], end[:, 2]) < high)
        start, end, path = start[level], end[level], path[level]                 # the rest passes below all crowns, or above
        center, radii = (torch.as_tensor(v, device=device) for v in (self.center, self.radii))
        out = torch.zeros(len(points), dtype=torch.float64, device=device)
        step = max(1, CHUNK // len(center))
        for i in range(0, len(start), step):
            a, b = start[i:i + step], end[i:i + step]
            seg, crown = _near(torch, a, b, center, radii)
            enter, leave = _crossing(torch, a[seg], b[seg], center[crown], radii[crown])
            inside = leave > enter
            share, of = _covered(torch, seg[inside], enter[inside], leave[inside])
            out.index_add_(0, path[i:i + step][of], share * torch.linalg.norm(b - a, dim=1)[of])
        return out.cpu().numpy()


def read_crowns(file) -> tuple[np.ndarray, np.ndarray]:
    """(center [K, 3], radii [K, 3]) from a file {"trees": [{"crown": {"center": [x, y, z], "radii": [rx, ry, rz]}, "radio"}, ...]}.
    An export of a scene brings its own, crowns.json, with one crown for each of its trunks. The scene.json of a realistic view
    has the same form; there a tree with radio false has no trunk in the radio mesh, and its crown is left out as well."""
    trees = json.loads(Path(file).read_text(encoding="utf-8"))["trees"]
    crowns = [t["crown"] for t in trees if t.get("crown") and t.get("radio", True)]
    return tuple(np.array([c[k] for c in crowns], float).reshape(-1, 3) for k in ("center", "radii"))


def _crowns_of_job(job, file: str | None) -> tuple[Path, str]:
    """(the file with the crowns, its name for the record). A relative `file` lies in the site folder, or in the current one for
    a scene.file, which needs no site."""
    if file is None:
        path = _crowns_of_scene(job)
        return path, path.relative_to(job.root).as_posix()
    if Path(file).is_absolute() or job["scene.file"]:
        return Path(file), Path(file).as_posix()
    return Path(job.root) / file, Path(file).as_posix()


def _crowns_of_scene(job) -> Path:
    from ..world.scene import variant_folder
    if job["scene.file"]:
        raise ValueError("foliage needs a file with crowns (foliage.crowns) for a scene that is not a site's")
    file = variant_folder(job["scene"], job.site(), job.root) / "crowns.json"
    if not file.exists():
        raise ValueError(f"the scene {job['scene.version']} has no crowns ({file} is missing): name a file in foliage.crowns")
    return file


# ------------------------------------------------------------------------------------------ geometry
def _near(torch, a, b, center, radii):
    """(segment, crown) of the pairs where the segment passes through the ball around the crown. In single precision near the
    origin, with a margin that covers its rounding."""
    o = center.mean(0)
    a, d, c = (a - o).to(torch.float32), (b - a).to(torch.float32), (center - o).to(torch.float32)
    length2 = (d * d).sum(1).clamp(min=1e-12)[:, None]
    ahead = d @ c.T - (a * d).sum(1)[:, None]                                    # how far the crown lies along the segment, times its length
    share = (ahead / length2).clamp_(0, 1)                                       # of the point nearest to the crown
    away2 = (a * a).sum(1)[:, None] + (c * c).sum(1) - 2 * (a @ c.T) + share * (share * length2 - 2 * ahead)
    return torch.nonzero(away2 < (radii.amax(1).to(torch.float32) + 0.05) ** 2 + 0.1, as_tuple=True)


def _crossing(torch, a, b, center, radii):
    """(from, to), as shares of the segment, where it is inside the ellipsoid; from >= to where it misses."""
    p, d = (a - center) / radii, (b - a) / radii                                                       # the ellipsoid as a unit ball
    dd, pd = (d * d).sum(1).clamp(min=1e-30), (p * d).sum(1)
    root = (pd ** 2 - dd * ((p * p).sum(1) - 1)).clamp(min=0).sqrt()
    return ((-pd - root) / dd).clamp(0, 1), ((-pd + root) / dd).clamp(0, 1)


def _covered(torch, seg, enter, leave):
    """(share, segment): what each interval adds to the part of its segment that earlier intervals already cover."""
    order = torch.argsort(seg + enter)                                                                 # by segment, then by start
    seg, begin, end = seg[order], (seg + enter)[order], (seg + leave)[order]
    reached = torch.cat([end[:1] * 0 - 1, torch.cummax(end, 0).values[:-1]]) if len(end) else end      # by all before, segments in a row
    return (end - torch.maximum(begin, reached)).clamp(min=0), seg
