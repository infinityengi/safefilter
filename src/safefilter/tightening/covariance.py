"""Linearized closed-loop covariance tubes for a supplied shifted plan."""

from math import log1p
from statistics import NormalDist

import numpy as np

from safefilter.types import FloatArray


class CovarianceTube:
    """Back-offs for one covariance source at a fixed horizon and dimensions.

    Supply discrete Jacobians ``A`` (N, n_x, n_x), ``B`` (N, n_x, n_u),
    gains ``K`` (N, n_u, n_x), and optional PSD process noise ``Q``
    (N, n_x, n_x) for the shifted plan. Refresh them with ``set_dynamics``
    when the plan changes. Keep independent uncertainty sources in separate
    tubes; do not inject epistemic covariance.
    """

    name = "covariance"

    def __init__(
        self,
        A: FloatArray,
        B: FloatArray,
        K: FloatArray,
        n_constraints: int,
        *,
        Q: FloatArray | None = None,
        probability: float = 0.95,
        enabled: bool = True,
    ) -> None:
        if A.ndim != 3 or B.ndim != 3:
            raise ValueError("A and B must be stage-major matrix stacks")
        self._horizon, self._nx, _ = A.shape
        self._nu = B.shape[2]
        if min(self._horizon, self._nx, self._nu, n_constraints) < 1:
            raise ValueError("horizon, state, input and constraint counts must be positive")
        if not 0.5 <= probability < 1:
            raise ValueError("probability must be in [0.5, 1)")
        self.enabled = enabled
        self._normal = NormalDist().inv_cdf(probability)
        self._chi2 = -2.0 * log1p(-probability)
        self._acl = np.empty((self._horizon, self._nx, self._nx))
        self._gains = np.empty((self._horizon, self._nu, self._nx))
        self._noise = np.empty_like(self._acl)
        self._sigma = np.empty((self._horizon + 1, self._nx, self._nx))
        self._input_sigma = self._sigma[:-1]
        self._scratch = np.empty((self._nx, self._nx))
        self._state_margin = np.empty((self._horizon + 1, n_constraints))
        self._gradient_shape = (self._horizon + 1, n_constraints, self._nx)
        self._input_margin = np.empty((self._horizon, self._nu))
        self._distance = np.empty(self._horizon + 1)
        self._distance_scratch = np.empty_like(self._distance)
        self._stages = tuple(
            zip(
                self._acl,
                self._acl.swapaxes(-1, -2),
                self._input_sigma,
                self._sigma[1:],
                self._noise,
                strict=True,
            )
        )
        self.set_dynamics(A, B, K, Q)

    def set_dynamics(
        self, A: FloatArray, B: FloatArray, K: FloatArray, Q: FloatArray | None = None
    ) -> None:
        """Update discrete linearizations, feedback gains and noise for the shifted plan."""
        if A.shape != self._acl.shape or B.shape != (self._horizon, self._nx, self._nu):
            raise ValueError("A and B must match the tube dimensions")
        if K.shape != self._gains.shape or (Q is not None and Q.shape != self._noise.shape):
            raise ValueError("K and Q must match the tube dimensions")
        np.matmul(B, K, out=self._acl)
        np.add(A, self._acl, out=self._acl)
        np.copyto(self._gains, K)
        if Q is None:
            self._noise.fill(0.0)
        else:
            np.copyto(self._noise, Q)
        self._propagated = False

    def margins(
        self,
        predicted_states: FloatArray,
        predicted_inputs: FloatArray,
        constraint_gradients: FloatArray,
        P0: FloatArray | None,
    ) -> FloatArray:
        """Propagate from PSD ``P0`` (zero if absent) and project onto half-spaces.

        Gradients have shape ``(N + 1, n_c, n_x)``. The returned ``(N + 1, n_c)``
        buffer is overwritten by the next call. The plan arrays must correspond
        to the linearizations and gains supplied via ``set_dynamics``.
        """
        if predicted_states.shape != (self._horizon + 1, self._nx):
            raise ValueError("predicted_states must match the tube dimensions")
        if predicted_inputs.shape != (self._horizon, self._nu):
            raise ValueError("predicted_inputs must match the tube dimensions")
        if constraint_gradients.shape != self._gradient_shape:
            raise ValueError("constraint_gradients must match the tube dimensions")
        if P0 is not None and P0.shape != self._scratch.shape:
            raise ValueError("P0 must match the state covariance dimensions")

        if not self.enabled:
            self._sigma.fill(0.0)
            self._state_margin.fill(0.0)
        else:
            if P0 is None:
                self._stages[0][2].fill(0.0)
            else:
                np.copyto(self._stages[0][2], P0)
            for acl, acl_t, current, next_cov, noise in self._stages:
                np.matmul(acl, current, out=self._scratch)
                np.matmul(self._scratch, acl_t, out=next_cov)
                np.add(next_cov, noise, out=next_cov)
            self._project(constraint_gradients, self._sigma, self._state_margin)
        self._propagated = True
        return self._state_margin

    def _project(self, rows: FloatArray, covariance: FloatArray, out: FloatArray) -> None:
        np.einsum("nci,nij,ncj->nc", rows, covariance, rows, out=out)
        np.maximum(out, 0.0, out=out)
        np.sqrt(out, out=out)
        np.multiply(out, self._normal, out=out)

    def input_margins(self) -> FloatArray:
        """Return ``(N, n_u)`` back-offs for both sides of the input bounds.

        Call after ``margins`` for the current plan. The result is a reused buffer.
        """
        if not self._propagated:
            raise RuntimeError("margins must be computed before input_margins")
        self._project(self._gains, self._input_sigma, self._input_margin)
        return self._input_margin

    def distance_limits(self, radius: float, coordinates: tuple[int, int] = (0, 1)) -> FloatArray:
        """Return effective 2-D radii (N + 1,) from the selected state coordinates.

        Call after ``margins`` for the current plan. Negative radii represent
        infeasibility. The result is a reused buffer.
        """
        if not self._propagated:
            raise RuntimeError("margins must be computed before distance_limits")
        i, j = coordinates
        if i == j or not (0 <= i < self._nx and 0 <= j < self._nx):
            raise ValueError("coordinates must identify two distinct state dimensions")
        a, d = self._sigma[:, i, i], self._sigma[:, j, j]
        out, scratch = self._distance, self._distance_scratch
        # For a symmetric 2x2 covariance, lambda_max = (a + d + hypot(a-d, 2b))/2.
        np.subtract(a, d, out=out)
        np.add(self._sigma[:, i, j], self._sigma[:, j, i], out=scratch)
        np.hypot(out, scratch, out=out)
        np.add(a, d, out=scratch)
        np.add(out, scratch, out=out)
        np.maximum(out, 0.0, out=out)
        np.multiply(out, 0.5 * self._chi2, out=out)
        np.sqrt(out, out=out)
        np.subtract(radius, out, out=out)
        return out
