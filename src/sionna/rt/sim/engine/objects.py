"""Names of scene objects that outlive a process.

Sionna numbers the objects of a scene anew in every process, so the same wall has another `object_id` in the next one
(LESSONS 66). Inside a process the engine uses these live ids; whatever is written to a file names an object by its
stable id: the rank of its name in the scene.
"""
from __future__ import annotations

import numpy as np


class ObjectIds:
    """Translates between live and stable object ids of one loaded scene. -1 (no object) stays -1.

    stored: {stable id: object name}, as the objects.json of a finished run says it; by default the ranks of the names."""

    def __init__(self, scene, stored: dict[int, str] | None = None):
        live_of_name = {name: int(o.object_id) for name, o in scene.objects.items()}
        self.names = dict(enumerate(sorted(live_of_name))) if stored is None else stored
        missing = sorted(set(self.names.values()) - set(live_of_name))
        if missing:
            raise KeyError(f"objects of the run missing from the scene: {missing[:5]}")
        pairs = [(stable, live_of_name[name]) for stable, name in self.names.items()]
        self._live = _table(pairs)
        self._stable = _table([(live, stable) for stable, live in pairs])

    @classmethod
    def on_paper(cls, names: dict[int, str]) -> "ObjectIds":
        """For a process that has loaded no scene: its live ids are the stable ones."""
        out = cls.__new__(cls)
        out.names = names
        out._live = out._stable = np.arange(len(names))
        return out

    @classmethod
    def of_run(cls, scene, objects_json: dict) -> "ObjectIds":
        """For the chains of a finished run, from its objects.json."""
        return cls(scene, {int(k): v["name"] for k, v in objects_json.items()})

    def live(self, stable) -> np.ndarray:
        return _look_up(self._live, stable)

    def stable(self, live) -> np.ndarray:
        return _look_up(self._stable, live)


def _table(pairs: list) -> np.ndarray:
    """Array t with t[a] = b for every pair (a, b), and -1 where there is none."""
    a, b = np.array(pairs, np.int64).T
    table = np.full(a.max() + 1, -1, np.int64)
    table[a] = b
    return table


def _look_up(table: np.ndarray, ids) -> np.ndarray:
    ids = np.asarray(ids, np.int64)
    known = (ids >= 0) & (ids < len(table))
    out = np.where(known, table[np.where(known, ids, 0)], -1)
    if ((ids >= 0) & (out < 0)).any():
        raise KeyError("an object id that this scene does not have")
    return out
