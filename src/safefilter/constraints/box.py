"""Elementwise state and input box constraints."""

from dataclasses import dataclass, field

import numpy as np

from safefilter.types import FloatArray


@dataclass(frozen=True, eq=False)
class BoxConstraints:
    """Closed state and input boxes with shapes ``(n_x,)`` and ``(n_u,)``."""

    x_lower: FloatArray
    x_upper: FloatArray
    u_lower: FloatArray
    u_upper: FloatArray
    _dh_dx: FloatArray = field(init=False, repr=False)
    _dh_du: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate and copy bounds; cache the constant Jacobians."""
        for lower_name, upper_name in (("x_lower", "x_upper"), ("u_lower", "u_upper")):
            lower = np.array(getattr(self, lower_name), dtype=np.float64)
            upper = np.array(getattr(self, upper_name), dtype=np.float64)
            if lower.ndim != 1 or not lower.size or upper.shape != lower.shape:
                raise ValueError("bound pairs must be nonempty 1-D arrays of matching shape")
            if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
                raise ValueError("bounds must be finite")
            if (lower > upper).any():
                raise ValueError("lower bounds must not exceed upper bounds")
            lower.setflags(write=False)
            upper.setflags(write=False)
            object.__setattr__(self, lower_name, lower)
            object.__setattr__(self, upper_name, upper)

        n_x, n_u = self.x_lower.size, self.u_lower.size
        n_rows = 2 * (n_x + n_u)
        dh_dx = np.zeros((n_rows, n_x))
        dh_du = np.zeros((n_rows, n_u))
        dh_dx[:n_x] = np.eye(n_x)
        dh_dx[n_x : 2 * n_x] = -dh_dx[:n_x]
        dh_du[2 * n_x : 2 * n_x + n_u] = np.eye(n_u)
        dh_du[2 * n_x + n_u :] = -dh_du[2 * n_x : 2 * n_x + n_u]
        dh_dx.setflags(write=False)
        dh_du.setflags(write=False)
        object.__setattr__(self, "_dh_dx", dh_dx)
        object.__setattr__(self, "_dh_du", dh_du)

    def h(self, x: FloatArray, u: FloatArray) -> FloatArray:
        """Return residuals ``[x-x_upper, x_lower-x, u-u_upper, u_lower-u]``."""
        if x.shape != self.x_lower.shape:
            raise ValueError(f"state must have shape {self.x_lower.shape}")
        if u.shape != self.u_lower.shape:
            raise ValueError(f"input must have shape {self.u_lower.shape}")
        return np.concatenate(
            (x - self.x_upper, self.x_lower - x, u - self.u_upper, self.u_lower - u)
        )

    def gradients(self) -> tuple[FloatArray, FloatArray]:
        """Return read-only Jacobians ``(dh/dx, dh/du)`` in residual row order."""
        return self._dh_dx, self._dh_du

    def contains(self, x: FloatArray, u: FloatArray) -> bool:
        """Return whether all stage residuals are nonpositive, including the boundary."""
        return bool((self.h(x, u) <= 0.0).all())
