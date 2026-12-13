"""Six-state extended Kalman filter for the racing vehicle."""

from __future__ import annotations

import math

import numpy as np

from safefilter.types import DynamicsModel, FloatArray


def _wrap_heading(angle: float) -> float:
    return (angle + math.pi) % math.tau - math.pi


class RacingEKF:
    """Estimate ``[X, Y, heading, v_x, v_y, yaw_rate]`` in SI units at 50 Hz.

    Initialize with a state vector ``(6,)`` and a symmetric positive-definite
    covariance ``(6, 6)``. The model must use the same state order and take
    ``[rear_longitudinal_force, steer]`` in N and rad.
    """

    dt_s = 0.02

    def __init__(
        self, model: DynamicsModel, initial_state: FloatArray, initial_covariance: FloatArray
    ) -> None:
        if (model.n_x, model.n_u) != (6, 2):
            raise ValueError("Model must have six states and two inputs")
        if initial_state.shape != (6,) or not np.all(np.isfinite(initial_state)):
            raise ValueError("Initial state must be a finite six-vector")
        if (
            initial_covariance.shape != (6, 6)
            or not np.all(np.isfinite(initial_covariance))
            or not np.allclose(initial_covariance, initial_covariance.T, rtol=0, atol=1e-12)
        ):
            raise ValueError("Initial covariance must be a finite symmetric 6x6 matrix")
        covariance = (initial_covariance + initial_covariance.T) * 0.5
        try:
            np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Initial covariance must be positive definite") from exc

        self._model = model
        self._state = initial_state.copy()
        self._covariance = covariance
        self._identity = np.eye(6)
        self._observation = self._identity[[0, 1, 2, 3, 5]]
        # Nominal per-tick process noise estimates, including tyre and actuator mismatch.
        self._process_covariance = np.diag(np.square([0.004, 0.004, 0.001, 0.02, 0.025, 0.012]))

    def step(
        self, command: FloatArray, measurement: FloatArray, *, position_sigma_m: float = 0.05
    ) -> tuple[FloatArray, FloatArray]:
        """Predict one 20 ms tick, then assimilate the sensor measurement.

        ``command`` has shape ``(2,)`` and applies over the prediction interval.
        ``measurement`` is ``[X, Y, heading, v_x, yaw_rate]`` in SI units at the
        end of the interval; this method does not compensate sensor latency.
        ``position_sigma_m`` is the positive per-axis position standard deviation.
        Return independent copies of the posterior state ``(6,)`` and covariance
        ``(6, 6)`` with heading in ``[-pi, pi)``.
        """
        if command.shape != (2,) or not np.all(np.isfinite(command)):
            raise ValueError("Command must be a finite two-vector")
        if measurement.shape != (5,) or not np.all(np.isfinite(measurement)):
            raise ValueError("Measurement must be a finite five-vector")
        if not math.isfinite(position_sigma_m) or position_sigma_m <= 0.0:
            raise ValueError("Position sigma must be finite and positive")

        a, _ = self._model.linearize(self._state, command, self.dt_s)
        predicted = self._model.step(self._state, command, self.dt_s)
        covariance = a @ self._covariance @ a.T + self._process_covariance

        h = self._observation
        r = np.diag(np.square([position_sigma_m, position_sigma_m, 0.015, 0.10, 0.02]))
        innovation = measurement - h @ predicted
        innovation[2] = _wrap_heading(innovation[2])
        cross_covariance = covariance @ h.T
        gain = np.linalg.solve(h @ cross_covariance + r, cross_covariance.T).T
        state = predicted + gain @ innovation
        state[2] = _wrap_heading(state[2])

        # Joseph form preserves positive definiteness better than subtracting K H P.
        residual = self._identity - gain @ h
        posterior = residual @ covariance @ residual.T + gain @ r @ gain.T
        self._covariance = (posterior + posterior.T) * 0.5
        self._state = state
        return state.copy(), self._covariance.copy()
