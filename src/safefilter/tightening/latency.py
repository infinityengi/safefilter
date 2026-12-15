"""Covariance back-offs for uncompensated delay and jitter."""

import casadi as ca
import numpy as np

from safefilter.estimation.latency_tracker import LatencyTracker
from safefilter.tightening.covariance import CovarianceTube
from safefilter.types import DynamicsModel, FloatArray


class LatencyTube:
    """Project residual-delay uncertainty along the discrete closed-loop plan.

    ``A``, ``B`` and ``K`` are the stage-major stacks accepted by
    :class:`CovarianceTube`. For parameterized dynamics, supply the nominal
    model parameters at stage zero and refresh them when the plan changes.
    """

    name = "latency"

    def __init__(
        self,
        tracker: LatencyTracker,
        model: DynamicsModel,
        A: FloatArray,
        B: FloatArray,
        K: FloatArray,
        n_constraints: int,
        *,
        model_parameters: FloatArray | None = None,
        probability: float = 0.95,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self._tracker = tracker
        self._tube = CovarianceTube(A, B, K, n_constraints, probability=probability)
        horizon, nx, _ = A.shape
        nu = B.shape[2]
        if (nx, nu) != (model.n_x, model.n_u):
            raise ValueError("A and B must match the model dimensions")
        self._state_shape = (horizon + 1, nx)
        self._input_shape = (horizon, nu)
        self._x0 = np.empty(nx)
        self._u0 = np.empty(nu)
        self._u_prev = np.empty(nu)
        self._has_previous_input = False
        self._du = np.empty(nu)
        self._sigma0 = np.empty((nx, nx))
        self._f = np.empty(nx)
        self._f_column = self._f[:, None]
        self._f_row = self._f[None, :]
        # Bind a contiguous vector and view CasADi's column-major output as a matrix.
        self._bc_data = np.empty(nx * nu)
        self._bc = self._bc_data.reshape((nx, nu), order="F")
        self._weighted_bc = np.empty((nx, nu))
        self._weighted_bc_t = self._weighted_bc.T
        self._jump_covariance = np.empty_like(self._sigma0)

        x, u, p, rhs = model.casadi_dynamics()
        self._parameters = np.empty(p.numel())
        if model_parameters is not None:
            self.set_model_parameters(model_parameters)
        elif self._parameters.size:
            raise ValueError("model_parameters must be supplied for parameterized dynamics")
        evaluate = ca.Function(
            "latency_dynamics", [x, u, p], [ca.densify(rhs), ca.densify(ca.jacobian(rhs, u))]
        )
        self._buffer, self._evaluate = evaluate.buffer()
        self._buffer.set_arg(0, self._x0.data)  # type: ignore[call-arg]
        self._buffer.set_arg(1, self._u0.data)  # type: ignore[call-arg]
        if self._parameters.size:
            self._buffer.set_arg(2, self._parameters.data)  # type: ignore[call-arg]
        self._buffer.set_res(0, self._f.data)  # type: ignore[call-arg]
        self._buffer.set_res(1, self._bc_data.data)  # type: ignore[call-arg]

    def set_dynamics(self, A: FloatArray, B: FloatArray, K: FloatArray) -> None:
        """Refresh discrete linearizations and gains for the shifted plan."""
        self._tube.set_dynamics(A, B, K)

    def set_model_parameters(self, parameters: FloatArray) -> None:
        """Copy the current stage-zero parameters as a vector."""
        if parameters.shape != self._parameters.shape:
            raise ValueError("parameters must match the model parameter dimensions")
        np.copyto(self._parameters, parameters)

    def set_previous_input(self, u_prev: FloatArray | None) -> None:
        """Copy the last applied input ``(n_u,)``; ``None`` clears it on reset.

        Without input history, assume no command jump rather than treating a
        prior nominal prediction as an applied command.
        """
        if u_prev is not None:
            if u_prev.shape != self._u_prev.shape:
                raise ValueError("u_prev must match the model input dimensions")
            np.copyto(self._u_prev, u_prev)
        self._has_previous_input = u_prev is not None

    def margins(
        self,
        predicted_states: FloatArray,
        predicted_inputs: FloatArray,
        constraint_gradients: FloatArray,
        P0: FloatArray | None,
    ) -> FloatArray:
        """Return half-space margins in a reused buffer, ignoring estimator ``P0``."""
        if predicted_states.shape != self._state_shape:
            raise ValueError("predicted_states must match the tube dimensions")
        if predicted_inputs.shape != self._input_shape:
            raise ValueError("predicted_inputs must match the tube dimensions")

        residual_s, jitter_s = self._tracker.residual_s, self._tracker.jitter_s
        delay_variance = residual_s * residual_s + jitter_s * jitter_s
        self._tube.enabled = self.enabled and delay_variance != 0.0
        if self._tube.enabled:
            np.copyto(self._x0, predicted_states[0])
            np.copyto(self._u0, predicted_inputs[0])
            self._evaluate()
            if self._buffer.ret() != 0:
                raise RuntimeError("continuous latency dynamics evaluation failed")
            np.multiply(self._f_column, self._f_row, out=self._sigma0)
            if self._has_previous_input:
                np.subtract(self._u0, self._u_prev, out=self._du)
                np.abs(self._du, out=self._du)
                np.multiply(self._bc, self._du, out=self._weighted_bc)
                np.matmul(self._weighted_bc, self._weighted_bc_t, out=self._jump_covariance)
                np.add(self._sigma0, self._jump_covariance, out=self._sigma0)
            np.multiply(self._sigma0, delay_variance, out=self._sigma0)
        return self._tube.margins(
            predicted_states,
            predicted_inputs,
            constraint_gradients,
            self._sigma0 if self._tube.enabled else None,
        )
