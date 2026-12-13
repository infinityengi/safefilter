"""Lateral tyre force models for the single-track dynamics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import casadi as ca


@dataclass(frozen=True)
class LinearTyre:
    """Unsaturated lateral force with cornering stiffness in N/rad."""

    stiffness_n_per_rad: float

    def __post_init__(self) -> None:
        """Validate the cornering stiffness."""
        if not math.isfinite(self.stiffness_n_per_rad) or self.stiffness_n_per_rad <= 0:
            raise ValueError("Cornering stiffness must be finite and positive")

    def force(self, slip_rad: float) -> float:
        """Return lateral force in N for a slip angle in radians."""
        return self.stiffness_n_per_rad * slip_rad

    def casadi_force(self, slip_rad: ca.SX) -> ca.SX:
        """Return the symbolic lateral force in N."""
        return self.stiffness_n_per_rad * slip_rad


@dataclass(frozen=True)
class PacejkaTyre:
    """Lateral ``D sin(C atan(B alpha))`` with peak force D and slope BCD."""

    stiffness_n_per_rad: float
    peak_force_n: float
    shape: float = 1.3

    def __post_init__(self) -> None:
        """Validate the stiffness, peak force and shape."""
        values = (self.stiffness_n_per_rad, self.peak_force_n, self.shape)
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError("Tyre stiffness, peak force and shape must be finite and positive")

    @property
    def _b(self) -> float:
        return self.stiffness_n_per_rad / (self.shape * self.peak_force_n)

    def force(self, slip_rad: float) -> float:
        """Return lateral force in N for a slip angle in radians."""
        return self.peak_force_n * math.sin(self.shape * math.atan(self._b * slip_rad))

    def casadi_force(self, slip_rad: ca.SX) -> ca.SX:
        """Return the symbolic lateral force in N."""
        return self.peak_force_n * ca.sin(self.shape * ca.atan(self._b * slip_rad))
