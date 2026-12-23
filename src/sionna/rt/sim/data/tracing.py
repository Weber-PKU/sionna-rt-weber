"""Settings of a ray launch and of the guard that keeps one from losing paths: plain data, read by the engine and by the check
of a job."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class TraceConfig:
    """Arguments of sionna.rt.PathSolver, all explicit (defaults differ between versions and solvers)."""
    max_depth: int = 4
    samples_per_src: int = 2_000_000
    max_num_paths_per_src: int = 1_000_000
    los: bool = True
    specular_reflection: bool = True
    diffuse_reflection: bool = False
    refraction: bool = False
    diffraction: bool = True
    edge_diffraction: bool = False
    diffraction_lit_region: bool = True
    specular_suffixes: bool = False         # diffuse passes: every path that reaches the user over mirrors, weighted by its chance
    seed: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GuardConfig:
    """How a launch is kept from losing paths: it is repeated with more room, or for fewer users at a time (engine/launch.py)."""
    batch: int = 8                  # users per launch to begin with
    max_paths: int = 8_000_000      # candidates that a launch may hold at most (about 0.9 kB of the card's memory each)
