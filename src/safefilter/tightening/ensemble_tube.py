"""Calibrated velocity-residual tube and UPSi gate for the racing filter."""

from __future__ import annotations

from collections.abc import Callable
from math import ceil, isfinite, sqrt
from typing import TYPE_CHECKING, Protocol

import numpy as np

from safefilter.tightening.covariance import CovarianceTube
from safefilter.types import FloatArray

if TYPE_CHECKING:
    from safefilter.models.frenet_bicycle import FrenetBicycle


class _Predictor(Protocol):
    def predict(self, features: FloatArray) -> tuple[FloatArray, FloatArray]: ...


def substep_linearize(
    model: FrenetBicycle,
    x: FloatArray,
    u: FloatArray,
    dt: float,
    curvature: float | None = None,
    *,
    max_substep_s: float = 0.02,
    scratch: tuple[FloatArray, FloatArray, FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Compose <=20 ms RK4 steps under a held input for stable coarse ZOH Jacobians."""
    m = max(1, ceil(dt / max_substep_s - 1e-9))
    a1, b1 = model.linearize(x, u, dt / m, curvature)
    if m == 1:
        return a1, b1
    if scratch is None:
        nx, nu = a1.shape[0], b1.shape[1]
        a_pow = np.empty((nx, nx))
        a_tmp = np.empty((nx, nx))
        sum_a = np.empty((nx, nx))
        b_out = np.empty((nx, nu))
    else:
        a_pow, a_tmp, sum_a, b_out = scratch
    np.copyto(a_pow, a1)
    sum_a.fill(0.0)
    np.fill_diagonal(sum_a, 1.0)
    for _ in range(m - 1):
        sum_a += a_pow
        np.matmul(a_pow, a1, out=a_tmp)
        np.copyto(a_pow, a_tmp)
    np.matmul(sum_a, b1, out=b_out)
    return a_pow, b_out


class EnsembleTube(CovarianceTube):
    """Inject one calibrated residual covariance per transition, never disagreement.

    The predictor (normally :class:`NumpyEnsemble`) must be built for N+1 nodes.
    Its terminal feature repeats the last control, for certainty only. ``gain``
    supplies the ancillary (2, 6) feedback gain at the nominal longitudinal speed.
    Pass ``remove_calibration_scale`` (3,) to undo the predictor's conformal
    standard-deviation scale for both the tube and the certainty calculation.
    """

    name = "ensemble"

    def __init__(
        self,
        ensemble: _Predictor,
        model: FrenetBicycle,
        time_steps: FloatArray,
        gain: Callable[[float], FloatArray],
        n_constraints: int,
        *,
        probability: float = 0.95,
        enabled: bool = True,
        remove_calibration_scale: FloatArray | None = None,
        dt_gain: Callable[[float, float], FloatArray] | None = None,
        nominal_linearization: bool = False,
    ) -> None:
        if time_steps.ndim != 1 or not np.all(np.isfinite(time_steps) & (time_steps > 0)):
            raise ValueError("time_steps must be a vector of positive finite intervals")
        n = len(time_steps)
        super().__init__(
            np.zeros((n, 6, 6)),
            np.zeros((n, 6, 2)),
            np.zeros((n, 2, 6)),
            n_constraints,
            probability=probability,
            enabled=enabled,
        )
        self._ensemble, self._model, self._gain = ensemble, model, gain
        self._dt_gain = dt_gain
        self._nominal_linearization = nominal_linearization
        self._lin_x = np.zeros(6)
        self._lin_u = np.zeros(2)
        self._lin_scratch = (
            np.empty((6, 6)),
            np.empty((6, 6)),
            np.empty((6, 6)),
            np.empty((6, 2)),
        )
        self._dt = time_steps.copy()
        self._features = np.zeros((n + 1, 5))
        self._variance_factor = None
        if remove_calibration_scale is not None:
            if remove_calibration_scale.shape != (3,) or not np.all(
                np.isfinite(remove_calibration_scale) & (remove_calibration_scale > 0)
            ):
                raise ValueError("calibration scale must be a positive finite three-vector")
            self._variance_factor = np.square(np.reciprocal(remove_calibration_scale))
            if not np.all(np.isfinite(self._variance_factor) & (self._variance_factor > 0)):
                raise ValueError("inverse variance scale must be positive and finite")
        # The checkpoint owns the member count. Size all workspaces before the first tick.
        means, variances = ensemble.predict(self._features)
        if (
            means.ndim != 3
            or means.shape[0] == 0
            or means.shape[1:] != (n + 1, 3)
            or variances.shape != means.shape
        ):
            raise ValueError("ensemble outputs must have shape (members, N+1, 3)")
        # Bound NumPy's broadcast/reduction and LAPACK scratch independently of N.
        block_size = min(n + 1, 32)
        self._blocks = tuple(
            slice(i, min(i + block_size, n + 1)) for i in range(0, n + 1, block_size)
        )
        self._work = np.empty((means.shape[0], block_size, 3))
        self._positive = np.empty(self._work.shape, dtype=bool)
        self._node_work = np.empty((block_size, 3))
        self._diagonal = np.empty((n + 1, 3))
        self._noise_diagonal = np.einsum("nii->ni", self._noise[:, 3:, 3:])
        self.min_certainty = 1.0

    def assess(self, predicted_states: FloatArray, predicted_inputs: FloatArray) -> float:
        """Evaluate UPSi at all shifted nodes; keep only aleatoric noise for the tube."""
        if predicted_states.shape != (self._horizon + 1, 6) or predicted_inputs.shape != (
            self._horizon,
            2,
        ):
            raise ValueError("the racing plan must have shapes (N+1, 6) and (N, 2)")
        self._features[:, :3] = predicted_states[:, 3:6]
        self._features[:-1, 3:] = predicted_inputs
        self._features[-1, 3:] = predicted_inputs[-1]
        means, variances = self._ensemble.predict(self._features)
        smallest = np.min(variances)
        if not all(
            isfinite(a) for a in (np.min(means), np.max(means), smallest, np.max(variances))
        ):
            self.min_certainty = float("nan")
            return self.min_certainty
        if smallest < 0:
            raise ValueError("calibrated variances must be non-negative")

        self.min_certainty = 1.0
        for nodes in self._blocks:
            c = self._assess_block(means[:, nodes], variances[:, nodes], self._diagonal[nodes])
            if not isfinite(c):
                self.min_certainty = c
                return c
            self.min_certainty = min(self.min_certainty, c)
        self._noise_diagonal[:] = self._diagonal[:-1]
        return self.min_certainty

    def _assess_block(self, means: FloatArray, variances: FloatArray, bar: FloatArray) -> float:
        members, nodes, dims = means.shape
        work = self._work[:, :nodes]
        positive = self._positive[:, :nodes]
        temp = self._node_work[:nodes]
        # Scaled harmonic mean. A zero-variance member has infinite precision:
        # the harmonic mean is zero, including when every member agrees on zero.
        np.min(variances, axis=0, out=bar)
        np.greater(variances, 0, out=positive)
        work.fill(1.0)
        np.divide(bar, variances, out=work, where=positive)
        np.mean(work, axis=0, out=temp)
        np.divide(bar, temp, out=bar)
        if self._variance_factor is not None:
            np.multiply(bar, self._variance_factor, out=bar)
        np.subtract(means, means[:1], out=work)
        if not work.any():
            return 1.0
        np.mean(work, axis=0, out=temp)
        np.subtract(work, temp, out=work)
        work /= sqrt(members)
        by_node = work.swapaxes(0, 1)
        if np.min(bar) == 0:
            # tr(G) = d - tr((bar + spread)^+ spread); joint null directions agree.
            spread = by_node.swapaxes(1, 2) @ by_node
            total = spread.copy()
            np.einsum("nii->ni", total)[:] += bar
            if not isfinite(np.max(total)):
                return float("nan")
            disagreement = np.einsum("nij,nji->n", np.linalg.pinv(total, hermitian=True), spread)
            return float(np.clip(1 - np.max(disagreement) / dims, 0, 1))
        # Whitened disagreement has eigenvalues s^2. The UPSi gain has
        # eigenvalues 1/(1+s^2), including unit gain on any remaining dimensions.
        np.sqrt(bar, out=temp)
        np.divide(work, temp, out=work)
        if not (isfinite(np.min(work)) and isfinite(np.max(work))):
            return float("nan")
        singular = np.linalg.svd(by_node, compute_uv=False)
        np.hypot(singular, 1, out=singular)
        np.reciprocal(singular, out=singular)
        np.square(singular, out=singular)
        return float((np.min(singular.sum(axis=1)) + (dims - singular.shape[1])) / dims)

    def margins(
        self,
        predicted_states: FloatArray,
        predicted_inputs: FloatArray,
        constraint_gradients: FloatArray,
        P0: FloatArray | None,
        *,
        curvatures: FloatArray | None = None,
    ) -> FloatArray:
        """Project the ensemble track alone (estimator P0 belongs to a separate tube)."""
        if self.enabled:
            if not isfinite(self.assess(predicted_states, predicted_inputs)):
                self._state_margin.fill(np.nan)
                return self._state_margin
            for i, dt in enumerate(self._dt):
                x, u = predicted_states[i], predicted_inputs[i]
                kappa = None if curvatures is None else float(curvatures[i])
                speed = float(x[3])
                if self._nominal_linearization:
                    speed = max(speed, 1.0)
                    self._lin_x[0] = x[0]
                    self._lin_x[3] = speed
                    a, b = substep_linearize(
                        self._model,
                        self._lin_x,
                        self._lin_u,
                        float(dt),
                        kappa,
                        scratch=self._lin_scratch,
                    )
                else:
                    a, b = self._model.linearize(x, u, dt, kappa)
                k = self._gain(speed) if self._dt_gain is None else self._dt_gain(speed, float(dt))
                self._gains[i] = k
                np.matmul(b, k, out=self._acl[i])
                self._acl[i] += a
        else:
            self.min_certainty = 1.0
        return super().margins(predicted_states, predicted_inputs, constraint_gradients, None)
