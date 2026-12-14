"""Fixed and geometrically accumulated constraint margins."""

from math import isfinite, sqrt

import numpy as np

from safefilter.types import FloatArray


class _Schedule:
    def __init__(self, horizon: int, n_constraints: int, epsilon: float, enabled: bool) -> None:
        if horizon < 1 or n_constraints < 1:
            raise ValueError("horizon and n_constraints must be positive")
        if not isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and non-negative")
        self.enabled = enabled
        self._values = np.zeros((horizon + 1, n_constraints))
        self._zeros = np.zeros_like(self._values)
        self._zeros.setflags(write=False)

    def margins(
        self,
        predicted_states: FloatArray,
        predicted_inputs: FloatArray,
        constraint_gradients: FloatArray,
        P0: FloatArray | None,
    ) -> FloatArray:
        """Return the precomputed read-only margins of shape ``(N + 1, n_c)``."""
        return self._values if self.enabled else self._zeros


class ConstantSchedule(_Schedule):
    """L0 back-off of ``epsilon`` at all stages, including the terminal stage."""

    name = "constant"

    def __init__(
        self, horizon: int, n_constraints: int, epsilon: float, *, enabled: bool = True
    ) -> None:
        super().__init__(horizon, n_constraints, epsilon, enabled)
        self._values.fill(epsilon)
        self._values.setflags(write=False)


class GeometricSchedule(_Schedule):
    """L1 back-off accumulating powers of ``sqrt(rho)`` from a zero initial margin."""

    name = "geometric"

    def __init__(
        self, horizon: int, n_constraints: int, epsilon: float, rho: float, *, enabled: bool = True
    ) -> None:
        super().__init__(horizon, n_constraints, epsilon, enabled)
        if not 0 <= rho <= 1:
            raise ValueError("rho must be in [0, 1]")
        root = sqrt(rho)
        value = 0.0
        for row in self._values[1:]:
            value = epsilon + root * value
            row.fill(value)
        self._values.setflags(write=False)
