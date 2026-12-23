"""The passes of a trace: the three ways a job looks for paths, each with its own rays.

    1  line of sight, specular reflection and diffraction
    2  diffuse reflection
    3  transmission through thin objects that the job names (propagation/transmission.py)

Passes 1 and 3 are traced with isotropic V/H ports at an upright station: their paths are linear in the incident field,
so any antenna can be put on afterwards. The diffuse field is not (LESSONS 16), so pass 2 is traced with the station's
own polarization and orientation. Users always have upright V/H ports.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..data.devices import ISO_VH, ArraySpec
from ..data.jobspec import Job
from ..data.rawpaths import DIFFUSE, RawPaths
from ..data.tracing import TraceConfig


@dataclass(frozen=True)
class TracePass:
    """One pass of a job. transmitting: live ids of the objects a path of pass 3 may go through; it needs some."""
    number: int
    trace: TraceConfig
    ports: ArraySpec = ISO_VH
    transmitting: frozenset = frozenset()
    without_specular: bool = False        # pass 2 beside pass 1, which already holds the purely specular paths

    def __post_init__(self):
        if self.number == 3 and not self.transmitting:
            raise ValueError("pass 3 needs the objects that its paths may go through")

    @property
    def name(self) -> str:
        return f"pass{self.number}"

    @property
    def upright(self) -> bool:
        return self.number != 2

    @property
    def strict_objects(self) -> bool:
        """Whether a known chain must hit the very objects it names. Not where paths are transmitted: two faces may
        coincide there, and the other one is hit (LESSONS 61). What is hit then decides whether it is a path: holds()."""
        return self.number != 3

    def holds(self, types: np.ndarray, objects: np.ndarray) -> np.ndarray:
        """Which paths [P] of the solver, with interactions of these types on these live objects [P, depth], are paths of this
        pass: in pass 3 those that go through something, and only through what may transmit."""
        if self.number != 3:
            return np.ones(len(types), bool)
        from ..propagation.transmission import passes_through
        return passes_through(types, objects, self.transmitting)

    def orientation(self, station: dict) -> np.ndarray:
        """Orientation of the station in this pass."""
        return np.zeros(3) if self.upright else np.asarray(station["orientation"], float)

    def with_seed(self, seed: int) -> "TracePass":
        return replace(self, trace=replace(self.trace, seed=seed))

    def own(self, raw: RawPaths) -> tuple[RawPaths, dict]:
        """The launched paths that belong to this pass, and what was left out (pass 3; empty otherwise)."""
        if self.number == 3:
            from ..propagation.transmission import transmitted_mask
            keep, stats = transmitted_mask(raw, self.transmitting)
            return raw.masked(keep), stats
        if self.without_specular:
            return raw.masked(raw.has_type(DIFFUSE)), {}
        return raw, {}


def passes_of(job: Job, stage) -> list[TracePass]:
    """The passes of a job, in order. Pass 3 is left out when the scene has nothing that paths may go through."""
    out = []
    if job.trace(1):
        out.append(TracePass(1, job.trace(1)))
    if job.trace(2):
        ports = ArraySpec(1, 1, pattern="iso", polarization=job.system()["panel"].polarization)
        out.append(TracePass(2, job.trace(2), ports=ports, without_specular=bool(job.trace(1))))
    if job.trace(3):
        through = stage.transmitting(job)
        if through:
            out.append(TracePass(3, job.trace(3), transmitting=through))
    return out
