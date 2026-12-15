"""Estimator covariance back-offs in the racing model's Frenet coordinates."""

from math import cos, isfinite, sin

import numpy as np

from safefilter.estimation.ekf import RacingEKF
from safefilter.models.track import Track
from safefilter.tightening.covariance import CovarianceTube
from safefilter.types import FloatArray


def _set_frenet_jacobian(track: Track, state: FloatArray, jacobian: FloatArray) -> None:
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("state must be a finite Cartesian six-vector")
    x, y, yaw = map(float, state[:3])
    s, n, mu = track.cartesian_to_frenet(x, y, yaw)
    curvature = track.curvature(s)
    denominator = 1.0 - n * curvature
    if denominator <= 0.0:
        raise ValueError("pose must have a nonsingular local Frenet projection")

    heading = yaw - mu
    tx, ty = cos(heading), sin(heading)
    ds_dx, ds_dy = tx / denominator, ty / denominator
    jacobian[0, :2] = ds_dx, ds_dy
    jacobian[1, :2] = -ty, tx
    jacobian[2, :2] = -curvature * ds_dx, -curvature * ds_dy


def frenet_covariance(track: Track, state: FloatArray, P: FloatArray) -> FloatArray:
    """Map Cartesian covariance ``P (6, 6)`` to Frenet at ``state (6,)``.

    Replace ``[X, Y, psi]`` by ``[s, n, mu]``, keeping body-frame velocities
    and yaw rate unchanged, including their cross-covariances with pose.
    """
    if P.shape != (6, 6):
        raise ValueError("P must be a 6x6 Cartesian covariance")
    jacobian = np.eye(6)
    _set_frenet_jacobian(track, state, jacobian)
    return jacobian @ P @ jacobian.T


class EstimatorTube:
    """Replay EKF covariance to the current pose, then propagate it in Frenet.

    Supply shifted-plan Frenet dynamics and gains ``A, B, K`` as for
    :class:`CovarianceTube`. Before tightening a new estimate, supply the
    replay endpoint and Cartesian step Jacobians via ``set_replay``.
    """

    name = "estimation"

    def __init__(
        self,
        track: Track,
        ekf: RacingEKF,
        A: FloatArray,
        B: FloatArray,
        K: FloatArray,
        n_constraints: int,
        *,
        covariance_scale: float = 1.0,
        probability: float = 0.95,
        enabled: bool = True,
    ) -> None:
        if not isfinite(covariance_scale) or covariance_scale < 0:
            raise ValueError("covariance_scale must be finite and non-negative")
        if A.ndim != 3 or A.shape[1:] != (6, 6):
            raise ValueError("A must be a stage-major stack of 6x6 Frenet Jacobians")
        self.enabled = enabled
        self._track = track
        self._scale = covariance_scale
        self._tube = CovarianceTube(A, B, K, n_constraints, probability=probability)
        # The EKF has no public process-noise accessor; keep one source of truth.
        self._noise = ekf._process_covariance.copy()
        self._replay = np.empty((0, 6, 6))
        self._have_pose = False
        self._jacobian = np.eye(6)
        self._covariance = np.empty((6, 6))
        self._scratch = np.empty_like(self._covariance)

    def set_replay(self, state: FloatArray, jacobians: FloatArray) -> None:
        """Set the current Cartesian state and replay Jacobians ``(steps, 6, 6)``.

        ``state`` is the compensated endpoint, not the shifted plan's first
        state. Supply the discrete open-loop Jacobians in chronological order
        for the steps spanning ``tau_hat``; use an empty stack for zero delay.
        Each replay step injects the EKF's nominal process covariance once.
        """
        if jacobians.ndim != 3 or jacobians.shape[1:] != (6, 6) or not np.isfinite(jacobians).all():
            raise ValueError("replay Jacobians must be a finite (steps, 6, 6) stack")
        _set_frenet_jacobian(self._track, state, self._jacobian)
        self._replay = jacobians.copy()
        self._have_pose = True

    def set_dynamics(self, A: FloatArray, B: FloatArray, K: FloatArray) -> None:
        """Refresh discrete linearizations and gains for the shifted plan."""
        self._tube.set_dynamics(A, B, K)

    def margins(
        self,
        predicted_states: FloatArray,
        predicted_inputs: FloatArray,
        constraint_gradients: FloatArray,
        P0: FloatArray | None,
    ) -> FloatArray:
        """Return reused per-stage margins from a Cartesian EKF covariance ``(6, 6)``."""
        initial = None
        if self.enabled and P0 is not None:
            if P0.shape != (6, 6):
                raise ValueError("P0 must be a 6x6 Cartesian covariance")
            if not self._have_pose:
                raise RuntimeError("set_replay must supply the current pose before margins")
            covariance, scratch = self._covariance, self._scratch
            np.copyto(covariance, P0)
            for a in self._replay:
                np.matmul(a, covariance, out=scratch)
                np.matmul(scratch, a.T, out=covariance)
                np.add(covariance, self._noise, out=covariance)
            np.matmul(self._jacobian, covariance, out=scratch)
            np.matmul(scratch, self._jacobian.T, out=covariance)
            np.multiply(covariance, self._scale, out=covariance)
            initial = covariance
        return self._tube.margins(predicted_states, predicted_inputs, constraint_gradients, initial)

    def input_margins(self) -> FloatArray:
        """Return reused input back-offs after propagating the estimate."""
        return self._tube.input_margins()

    def distance_limits(self, radius: float, coordinates: tuple[int, int] = (0, 1)) -> FloatArray:
        """Return reused effective distance radii after propagating the estimate."""
        return self._tube.distance_limits(radius, coordinates)
