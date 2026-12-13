"""Closed state-box and standstill terminal sets."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from safefilter.constraints.box import BoxConstraints
from safefilter.types import FloatArray

if TYPE_CHECKING:
    from safefilter.models import DoubleIntegrator


@dataclass(frozen=True, eq=False)
class BoxTerminalSet:
    """Closed terminal state box with bounds of shape ``(n_x,)``."""

    x_lower: FloatArray
    x_upper: FloatArray

    def __post_init__(self) -> None:
        """Validate and copy the state bounds."""
        lower = np.array(self.x_lower, dtype=np.float64)
        upper = np.array(self.x_upper, dtype=np.float64)
        if lower.ndim != 1 or not lower.size or upper.shape != lower.shape:
            raise ValueError("bound pairs must be nonempty 1-D arrays of matching shape")
        if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
            raise ValueError("bounds must be finite")
        if (lower > upper).any():
            raise ValueError("lower bounds must not exceed upper bounds")
        lower.setflags(write=False)
        upper.setflags(write=False)
        object.__setattr__(self, "x_lower", lower)
        object.__setattr__(self, "x_upper", upper)

    def contains(self, x: FloatArray) -> bool:
        """Return whether state ``(n_x,)`` is inside or on the boundary."""
        if x.shape != self.x_lower.shape:
            raise ValueError(f"state must have shape {self.x_lower.shape}")
        return bool(((self.x_lower <= x) & (x <= self.x_upper)).all())


@dataclass(frozen=True)
class StandstillTerminalSet:
    """States ``[p, 0]`` in the closed position box, held by zero acceleration."""

    box: BoxConstraints

    def __post_init__(self) -> None:
        """Require double-integrator bounds that permit standstill."""
        if self.box.x_lower.shape != (2,) or self.box.u_lower.shape != (1,):
            raise ValueError("box must bound state [position, velocity] and input [acceleration]")
        if not self.box.x_lower[1] <= 0.0 <= self.box.x_upper[1]:
            raise ValueError("zero velocity must be inside the state box")
        if not self.box.u_lower[0] <= 0.0 <= self.box.u_upper[0]:
            raise ValueError("zero acceleration must be inside the input box")

    def contains(self, x: FloatArray) -> bool:
        """Return whether state ``(2,)`` is at standstill within the position bounds."""
        if x.shape != (2,):
            raise ValueError("state must have shape (2,)")
        return bool(x[1] == 0.0 and self.box.x_lower[0] <= x[0] <= self.box.x_upper[0])

    def check_invariance(
        self,
        model: "DoubleIntegrator",
        dt: float,
        rng: np.random.Generator,
        *,
        n_samples: int = 1000,
    ) -> bool:
        """Check that one model step with zero acceleration retains sampled terminal states."""
        if not isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        positions = rng.uniform(self.box.x_lower[0], self.box.x_upper[0], size=n_samples)
        u = np.zeros(1)
        return all(self.contains(model.step(np.array([p, 0.0]), u, dt)) for p in positions)
