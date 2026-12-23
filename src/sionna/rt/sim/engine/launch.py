"""Launching rays: from one station to many users, and never with a path silently lost.

Sionna's PathSolver keeps the candidates of a source in one buffer for all receivers and drops what does not fit, but it
counts all of them (Paths.num_candidates). A Launcher compares the two after every launch. If the buffer was too small it
launches again with one that is large enough, and if that would be larger than guard.max_paths or than the card has memory
for, for half of the users at a time. The next launch from the same station starts with the size that this one needed, so
after the first launch of a run almost none is repeated. The numbers of every launch are kept in RawPaths.meta["batches"],
so a run can prove that it lost nothing.
"""
from __future__ import annotations

import time
from dataclasses import asdict, replace
from functools import lru_cache

import numpy as np

from ..data.devices import ISO_VH, ArraySpec
from ..data.rawpaths import RawPaths
from ..data.site import engine_version
from ..data.tracing import GuardConfig, TraceConfig
from . import memory


class GuardError(RuntimeError):
    """A launch cannot be made complete within the limits of its guard."""


class Launcher:
    """Launches rays in a scene with one set of trace settings.

    The scene keeps its geometry and materials. Its radio devices and antenna arrays are replaced at every launch."""

    ROOM = 1.25                           # buffer size over the number of candidates expected, at least
    FIRST_BUFFER = 1 << 22                # enough for the first launch to 8 users at most stations
    BYTES = 900                           # on the card per candidate that the buffer can hold, at depth 6, solving included

    def __init__(self, scene, trace: TraceConfig, guard: GuardConfig | None = None, new_rays: bool = False,
                 diffraction_share: float | None = None):
        """new_rays: every seed has ray directions of its own. Otherwise all launches send the same rays, and the seed
        only decides what happens where they hit; launches that are united to find more should have new ones.
        diffraction_share: of the rays that meet an edge, how many go on from it (None: as Sionna has it)."""
        import sionna.rt as rt
        self.new_rays = new_rays
        self.scene = scene
        self.settings = trace
        self.guard = guard or GuardConfig()
        self.batch = self.guard.batch                    # users per launch; fewer once the card had no room for them
        self.first_buffer = max(self.FIRST_BUFFER, trace.max_num_paths_per_src)
        self.solver = rt.PathSolver()
        if diffraction_share is not None:                # of this solver alone, not of the class
            self.solver._candidate_generator.DIFFRACTION_SAMPLING_PROBABILITY = float(diffraction_share)
        self._expected: dict[tuple, int] = {}            # (station, group, first, last receiver) -> candidates of its last launch

    def trace(self, tx_position, tx_orientation, rx_positions, *, tx_ports: ArraySpec = ISO_VH,
              rx_ports: ArraySpec = ISO_VH, rx_velocities=None, tx_name: str = "bs", seed: int | None = None,
              meta: dict | None = None, group: int = -1) -> RawPaths:
        """The paths from one transmitter to all receivers, in the order of the receivers, each path once.

        tx_ports, rx_ports: single-element arrays; real arrays are put on afterwards (sim/data/synth.py).
        seed: of this launch, instead of the one in the settings. meta: kept with the paths. group: see launches()."""
        rx_positions = np.asarray(rx_positions, float).reshape(-1, 3)
        rx_velocities = np.zeros_like(rx_positions) if rx_velocities is None else np.asarray(rx_velocities, float).reshape(-1, 3)
        if tx_ports.num_rows * tx_ports.num_cols * rx_ports.num_rows * rx_ports.num_cols != 1:
            raise ValueError("launch with single-element ports; arrays are put on afterwards")
        parts = [RawPaths.from_sionna(paths, {"guard": record})
                 for _, _, paths, record in self.launches(tx_position, tx_orientation, rx_positions, tx_ports=tx_ports,
                                                          rx_ports=rx_ports, rx_velocities=rx_velocities,
                                                          tx_name=tx_name, seed=seed, group=group)]
        clear_devices(self.scene)
        if parts:                                            # Sionna returns some paths twice, all with a diffraction (LESSONS 60)
            found, copies = RawPaths.concat(parts).each_once()
            found.meta["duplicates_removed"] = copies
        else:
            found = _no_users(self.settings.max_depth, rx_ports, tx_ports)
        found.meta = {**self.about(tx_position, tx_orientation, rx_positions, rx_velocities, tx_ports=tx_ports,
                                   rx_ports=rx_ports, tx_name=tx_name, seed=seed), **(meta or {}), **found.meta}
        return found

    def about(self, tx_position, tx_orientation, rx_positions, rx_velocities, *, tx_ports: ArraySpec = ISO_VH,
              rx_ports: ArraySpec = ISO_VH, tx_name: str = "bs", seed: int | None = None) -> dict:
        """The meta data of what such a launch finds: where the devices are, with which ports, the settings, the versions."""
        settings, numbers = self.settings if seed is None else replace(self.settings, seed=int(seed)), lambda v: np.asarray(v, float).tolist()
        return {"tx": {"name": tx_name, "position": numbers(tx_position), "orientation": numbers(tx_orientation), "ports": tx_ports.to_dict()},
                "rx_ports": rx_ports.to_dict(), "frequency_hz": float(np.ravel(self.scene.frequency)[0]),
                "trace": settings.to_dict(), "guard_config": asdict(self.guard), "versions": versions(),
                "rx_positions": numbers(rx_positions), "rx_velocities": numbers(rx_velocities),
                "rx_orientations": [[0.0, 0.0, 0.0]] * len(rx_positions)}

    def launches(self, tx_position, tx_orientation, rx_positions, *, tx_ports: ArraySpec, rx_velocities,
                 rx_ports: ArraySpec = ISO_VH, tx_name: str = "bs", seed: int | None = None, group: int = -1):
        """The launches that trace() is made of, each complete: (first, last, paths, record) for the receivers
        first ... last - 1, with the sionna.rt.Paths and the guard's numbers. The devices stay in the scene.
        group: tells the receivers of one room (Stage.rooms) from those of another, as every group needs a buffer of its own size."""
        settings = self.settings if seed is None else replace(self.settings, seed=int(seed))
        waiting = [(i, min(i + self.batch, len(rx_positions))) for i in range(0, len(rx_positions), self.batch)]
        while waiting:
            first, last = waiting.pop(0)
            place_devices(self.scene, [{"name": tx_name, "position": tx_position, "orientation": tx_orientation}],
                          rx_positions[first:last], rx_velocities[first:last], tx_ports, rx_ports)
            size, start = self._buffer_size((tx_name, group, first, last)), time.time()
            try:
                paths = self.solver(self.scene, **{**settings.to_dict(), "max_num_paths_per_src": size},
                                    shift_directions=self.new_rays)
            except RuntimeError as error:
                if not memory.is_short(error):
                    raise
                waiting[:0] = self._with_less_memory(first, last, size, tx_name, group)
                continue
            found = self._expected[tx_name, group, first, last] = int(paths.num_candidates[0])
            if found <= size:
                record = {"rx": [first, last], "candidates": found, "buffer": size, "seconds": time.time() - start}
                if paths.suffixes is not None:           # paths after a diffuse reflection, and those with too small a weight
                    record["suffixes"], record["suffixes_too_rare"] = paths.suffixes
                yield first, last, paths, record
            elif size < self.guard.max_paths:
                waiting.insert(0, (first, last))
            elif last - first > 1:
                waiting[:0] = _halves(first, last)
            else:
                raise GuardError(f"receiver {first} of {tx_name} has {found} candidates or more, and guard.max_paths "
                                 f"allows {self.guard.max_paths}: raise it, or trace fewer rays or a smaller depth")
            del paths

    def _buffer_size(self, launch: tuple) -> int:
        """Room for the candidates that this launch had last time, and some more. A power of two, as the memory pool of
        Dr.Jit hands them out."""
        expected = self._expected.get(launch)
        wanted = self.first_buffer if expected is None else max(self.settings.max_num_paths_per_src, int(self.ROOM * expected))
        return min(1 << (wanted - 1).bit_length(), self.guard.max_paths)

    def _with_less_memory(self, first: int, last: int, size: int, tx_name: str, group: int) -> list[tuple[int, int]]:
        """What to launch when the card had no room for a launch: the same with the buffer that the job names, if it was
        larger only because nobody knew what is needed; else half of the users at a time, from now on."""
        memory.give_back()
        if (tx_name, group, first, last) not in self._expected and self.first_buffer > self.settings.max_num_paths_per_src:
            self.first_buffer = self.settings.max_num_paths_per_src
            return [(first, last)]
        if last - first == 1:
            raise memory.shortage(f"A launch from {tx_name} to a single user", size * self.BYTES)
        self.batch = (last - first + 1) // 2
        return _halves(first, last)


def _halves(first: int, last: int) -> list[tuple[int, int]]:
    middle = (first + last + 1) // 2
    return [(first, middle), (middle, last)]


def _no_users(depth: int, rx_ports: ArraySpec, tx_ports: ArraySpec) -> RawPaths:
    """What a launch to nobody finds."""
    nothing = lambda *shape, dtype=np.float32: np.zeros((0, *shape), dtype)
    return RawPaths(nothing(rx_ports.num_ports, tx_ports.num_ports, 0, dtype=np.complex64), nothing(0), nothing(0, 3), nothing(0, 3),
                    nothing(0), nothing(0, depth, dtype=np.uint8), nothing(0, dtype=bool), {"batches": []},
                    nothing(0, depth, dtype=np.int64), nothing(0, depth, dtype=np.int32), nothing(0, depth, 3))


# ---------------------------------------------------------------------- radio devices
def clear_devices(scene):
    for name in [*scene.transmitters, *scene.receivers]:
        scene.remove(name)


def place_devices(scene, stations: list[dict], rx_positions, rx_velocities, tx_ports: ArraySpec, rx_ports: ArraySpec):
    """Replaces the radio devices of the scene: `stations` (name, position, orientation) as transmitters, in order, and
    one upright receiver per row of rx_positions."""
    import sionna.rt as rt
    clear_devices(scene)
    scene.tx_array, scene.rx_array = _array(tx_ports), _array(rx_ports)
    numbers = lambda v: [float(x) for x in v]
    for s in stations:
        scene.add(rt.Transmitter(name=s["name"], position=numbers(s["position"]),
                                 orientation=numbers(s["orientation"])))
    for i, (position, velocity) in enumerate(zip(rx_positions, rx_velocities)):
        scene.add(rt.Receiver(name=f"rx{i}", position=numbers(position), orientation=[0.0, 0.0, 0.0],
                              velocity=numbers(velocity)))


@lru_cache(maxsize=None)
def _array(ports: ArraySpec):
    """One Sionna array per kind of antenna: a solver takes a new one for another program, and compiles it."""
    return ports.to_sionna()


def versions() -> dict:
    """Versions of what decides the result of a launch."""
    import drjit as dr
    import mitsuba as mi
    return {"sionna-rt": engine_version(), "mitsuba": mi.__version__, "drjit": dr.__version__}
