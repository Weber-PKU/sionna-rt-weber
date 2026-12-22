"""Specifications of antenna arrays and device orientations.

An ArraySpec is a plain, serialisable description of a Sionna PlanarArray. The pre-training panel of
eiw_mac (code/eiwmac/channels.py: 4 x 8, single polarised V, 38.901 element, half-wavelength spacing) is
PANEL_4x8_V. Raw paths are traced with isotropic ports (ISO_VH, or ISO_V for the diffuse pass).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

C0 = 299792458.0


@dataclass(frozen=True)
class ArraySpec:
    num_rows: int = 1
    num_cols: int = 1
    vertical_spacing: float = 0.5      # in wavelengths
    horizontal_spacing: float = 0.5    # in wavelengths
    pattern: str = "iso"               # Sionna pattern name: iso, dipole, hw_dipole, tr38901
    polarization: str = "V"            # Sionna polarization: V, H, VH, cross

    @property
    def num_slants(self) -> int:
        return 2 if self.polarization in ("VH", "cross") else 1

    @property
    def num_ports(self) -> int:
        return self.num_rows * self.num_cols * self.num_slants

    def to_sionna(self):
        import sionna.rt as rt
        return rt.PlanarArray(num_rows=self.num_rows, num_cols=self.num_cols,
                              vertical_spacing=self.vertical_spacing,
                              horizontal_spacing=self.horizontal_spacing,
                              pattern=self.pattern, polarization=self.polarization)

    def element(self) -> "ArraySpec":
        """The single element (all slants) of this array."""
        return ArraySpec(1, 1, pattern=self.pattern, polarization=self.polarization)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ArraySpec":
        return ArraySpec(**d)


PANEL_4x8_V = ArraySpec(4, 8, 0.5, 0.5, "tr38901", "V")
ISO_VH = ArraySpec(1, 1, pattern="iso", polarization="VH")
ISO_V = ArraySpec(1, 1, pattern="iso", polarization="V")


PANEL_4x8_X = ArraySpec(4, 8, 0.5, 0.5, "tr38901", "cross")        # the current system: 64 ports, +-45 deg
ISO_X = ArraySpec(1, 1, pattern="iso", polarization="cross")      # ... and a user with one +-45 deg pair


def job_antennas(job: dict) -> tuple[ArraySpec, ArraySpec, ArraySpec]:
    """(panel, UE antenna, isotropic ports of the diffuse pass) of a job. Its optional field "system" holds {panel, ue} as
    ArraySpec fields over the current system (PANEL_4x8_X, ISO_X; jobs before 2026-12-21 without the field meant
    PANEL_4x8_V and ISO_V). The diffuse pass is solved for the panel's polarization: it holds for that one only
    (LESSONS 16)."""
    sy = job.get("system") or {}
    panel = ArraySpec.from_dict({**PANEL_4x8_X.to_dict(), **sy.get("panel", {})})
    ue = ArraySpec.from_dict({**ISO_X.to_dict(), **sy.get("ue", {})})
    return panel, ue, ArraySpec(1, 1, pattern="iso", polarization=panel.polarization)


def wavelength(frequency_hz: float) -> float:
    return C0 / frequency_hz


def look_at_orientation(position, target) -> np.ndarray:
    """Sionna orientation (yaw, pitch, roll) [rad] whose boresight (local +x) points from position to target.

    Sionna rotates by R = Rz(yaw) Ry(pitch) Rx(roll); the boresight R x = (cos y cos p, sin y cos p, -sin p),
    so a target below the antenna gives a positive pitch (downtilt).
    """
    d = np.asarray(target, float) - np.asarray(position, float)
    yaw = math.atan2(d[1], d[0])
    pitch = math.atan2(-d[2], math.hypot(d[0], d[1]))
    return np.array([yaw, pitch, 0.0])


def sector_centre_orientation(position, azimuth_rad: float, centre_distance_m: float, ue_height_m: float = 1.5):
    """Orientation that aims the boresight at the centre of a coverage area, the rule of the pre-training UMi.

    Sionna's gen_single_sector_topology tilts a 10 m UMi base station down towards the sector centre
    (10 + 100) / 2 = 55 m away, i.e. by atan(10 / 55) = 10.3 deg (UE height not subtracted there).
    """
    p = np.asarray(position, float)
    target = p + np.array([centre_distance_m * math.cos(azimuth_rad), centre_distance_m * math.sin(azimuth_rad), 0.0])
    target[2] = ue_height_m
    return look_at_orientation(p, target)


def random_ue_orientations(n: int, rng: np.random.Generator) -> np.ndarray:
    """Random UE orientations as in the pre-training UMi: bearing, downtilt and slant uniform in [-pi/2, pi/2]
    (sionna.phy.channel.utils.random_ut_properties)."""
    return rng.uniform(-math.pi / 2, math.pi / 2, size=(n, 3))
