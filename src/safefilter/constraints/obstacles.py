"""Fixed-size costmap obstacle constraints for a circular robot."""

from dataclasses import dataclass
from math import isfinite

import casadi as ca

from safefilter.models.diff_drive import DiffDriveParams


@dataclass(frozen=True)
class ObstacleDiscs:
    """Top-K discs supplied by the costmap, as K consecutive (x, y, radius) triples in m."""

    count: int = 8
    robot_radius_m: float = DiffDriveParams.radius_m

    def __post_init__(self) -> None:
        """Validate the fixed OCP dimensions and physical footprint."""
        if self.count < 1:
            raise ValueError("obstacle count must be positive")
        if not isfinite(self.robot_radius_m) or self.robot_radius_m <= 0:
            raise ValueError("robot_radius_m must be finite and positive")

    def residual(self, x: ca.SX, p: ca.SX) -> ca.SX:
        """Return K squared-distance residuals (m², feasible when nonpositive).

        For tightening in metres, add the radial margin to each obstacle radius
        before evaluating this function, not to the squared-distance residual.
        """
        return (self.robot_radius_m + p[2::3]) ** 2 - (x[0] - p[::3]) ** 2 - (x[1] - p[1::3]) ** 2
