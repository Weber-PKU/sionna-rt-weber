"""Antennas, and which way they point.

An ArraySpec describes a planar array in plain numbers, as Sionna's PlanarArray takes them. Paths are traced with single
isotropic elements (ISO_VH: one V and one H port) and get the real antennas afterwards (synth.py).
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
    polarization: str = "V"            # Sionna polarization: V, H, VH, cross; after the tracing also R, L, RL (antenna.py)

    def __post_init__(self):
        for k in ("num_rows", "num_cols"):                                      # NumPy's small whole numbers would overflow in products
            if isinstance(getattr(self, k), np.integer):
                object.__setattr__(self, k, int(getattr(self, k)))

    @property
    def num_slants(self) -> int:
        return 2 if self.polarization in ("VH", "cross", "RL") else 1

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
        """The settings as a dictionary, as job and run files hold them."""
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ArraySpec":
        """The antenna that to_dict() described."""
        return ArraySpec(**d)


ISO_VH = ArraySpec(pattern="iso", polarization="VH")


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
