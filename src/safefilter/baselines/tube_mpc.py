"""Constant-margin racing MPC with straight-line LQR ancillary feedback."""

from collections.abc import Sequence
from dataclasses import replace
from math import isfinite, pi
from pathlib import Path
from time import monotonic
from typing import Literal

import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

from safefilter.config import FilterConfig
from safefilter.constraints import LowSpeedTerminalSet, TrackCorridor
from safefilter.filter import SafetyFilter
from safefilter.models import FrenetBicycle, Track
from safefilter.solvers import AcadosRacingBackend, CasadiRacingBackend
from safefilter.types import BackupController, FilterMode, FilterResult, FloatArray


def _cost(scales: Sequence[float], size: int) -> FloatArray:
    scale = np.asarray(scales, dtype=np.float64)
    if scale.shape != (size,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError(f"LQR scales must contain {size} positive finite values")
    return np.diag(1.0 / scale**2)


def _design_tube(
    a: FloatArray, b: FloatArray, q: FloatArray, r: FloatArray, disturbance_m: float
) -> tuple[FloatArray, FloatArray]:
    """Bound the lateral and input responses to persistent lateral displacement kicks."""
    p = solve_discrete_are(a, b, q, r)
    gain = -np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    f = a + b @ gain
    radius = float(max(abs(np.linalg.eigvals(f))))
    if not radius < 1:
        raise ValueError("the straight-line LQR closed loop must be stable")
    # For each output h, the unit-kick worst case is sum_i |h F^i e_n|.
    # Weight Cauchy-Schwarz by gamma^i: the other squared factor is h G h',
    # where G is the controllability Gramian of (F/gamma, e_n).
    gamma = (1 + radius) / 2
    lateral = np.eye(a.shape[0])[1]
    gramian = solve_discrete_lyapunov(f / gamma, np.outer(lateral, lateral))
    outputs = np.vstack((lateral, gain))
    energies = np.diag(outputs @ gramian @ outputs.T)
    bounds = disturbance_m * np.sqrt(np.maximum(energies, 0.0) / (1 - gamma**2))
    return gain, bounds


class TubeMpc(SafetyFilter):
    """Plan from the nominal centre and apply ``clip(v + K @ (x - z))``.

    The design disturbance is an additive displacement of at most
    ``disturbance_bound_m`` in the Frenet lateral coordinate per control tick.
    The fixed gain and bounds describe the unsaturated *linearized* model at
    ``lqr_speed_mps`` on a straight; they are not nonlinear invariance claims.
    ``min_clearance_m`` is the track-wide minimum usable half-width (after
    subtracting half the vehicle width). Cap once at 85% of this clearance,
    not at a different width every stage. A capped margin is a back-off, not
    the full worst-case bound. Reserve the corresponding input headroom in
    the nominal OCP; clip the actual command to the original physical box.
    """

    def __init__(
        self,
        model: FrenetBicycle,
        corridor: TrackCorridor,
        terminal_set: LowSpeedTerminalSet,
        backup: BackupController,
        *,
        u_lower: FloatArray,
        u_upper: FloatArray,
        disturbance_bound_m: float,
        min_clearance_m: float,
        lqr_speed_mps: float,
        state_scales: Sequence[float] = (2.0, 0.25, 0.12, 1.0, 1.0, 0.5),
        input_scales: Sequence[float] = (1000.0, 0.2),
        config: FilterConfig | None = None,
        solver_backend: Literal["casadi", "acados_racing"] = "casadi",
        build_dir: Path | None = None,
    ) -> None:
        config = config if config is not None else FilterConfig()
        if not isfinite(disturbance_bound_m) or disturbance_bound_m < 0:
            raise ValueError("disturbance_bound_m must be finite and nonnegative")
        if not isfinite(min_clearance_m) or min_clearance_m <= 0:
            raise ValueError("min_clearance_m must be finite and positive")
        if not isfinite(lqr_speed_mps) or lqr_speed_mps <= 0:
            raise ValueError("lqr_speed_mps must be finite and positive")
        if u_lower.shape != (2,) or u_upper.shape != (2,):
            raise ValueError("physical input bounds must be [force, steer] pairs")
        trim = np.array([0.0, 0.0, 0.0, lqr_speed_mps, 0.0, 0.0])
        a, b = model.linearize(trim, np.zeros(2), config.time_steps[0], curvature=0.0)
        self.gain, bounds = _design_tube(
            a,
            b,
            _cost(state_scales, model.n_x),
            _cost(input_scales, model.n_u),
            disturbance_bound_m,
        )
        self.gain.setflags(write=False)
        self._lower, self._upper = u_lower.copy(), u_upper.copy()
        if (u_lower + bounds[1:] > u_upper - bounds[1:]).any():
            raise ValueError("physical input box must accommodate the LQR feedback reserve")
        solver: CasadiRacingBackend | AcadosRacingBackend
        if solver_backend == "casadi":
            solver = CasadiRacingBackend(
                model, corridor, terminal_set, u_lower + bounds[1:], u_upper - bounds[1:], config
            )
        elif solver_backend == "acados_racing":
            if build_dir is None:
                solver = AcadosRacingBackend(
                    model,
                    corridor,
                    terminal_set,
                    u_lower + bounds[1:],
                    u_upper - bounds[1:],
                    config,
                )
            else:
                solver = AcadosRacingBackend(
                    model,
                    corridor,
                    terminal_set,
                    u_lower + bounds[1:],
                    u_upper - bounds[1:],
                    config,
                    build_dir=build_dir,
                )
        else:
            raise ValueError(f"unsupported tube MPC solver backend: {solver_backend}")
        # The supervisor plans from z, but emergency braking needs the last finite measurement.
        self._measured = np.zeros(model.n_x)
        super().__init__(model, solver, lambda _: backup(self._measured), config=config)
        self._margins = np.full((config.horizon + 1, 2), min(bounds[0], 0.85 * min_clearance_m))
        self._margins.setflags(write=False)
        self._has_tube = disturbance_bound_m > 0
        self._centres = np.empty((config.horizon + 1, model.n_x))
        self._centre_index: int | None = None

    def reset(self, x0: FloatArray) -> None:
        """Discard the old tube and warm start; initialize the new centre at ``x0``."""
        super().reset(x0)
        self._measured[:] = self._centres[0] = x0
        self._centre_index = 0

    def filter(
        self,
        x_hat: FloatArray,
        u_plan: FloatArray,
        t_meas: float,
        P_est: FloatArray | None = None,
        context: dict[str, object] | None = None,
    ) -> FilterResult:
        """Solve with the fixed margin and report the *applied* input and intervention."""
        start = monotonic()
        if context is not None and "margins" in context:
            raise ValueError("B3 margins must come from the configured disturbance bound")
        z = x_hat
        if x_hat.shape == self._measured.shape and np.isfinite(x_hat).all():
            self._measured[:] = x_hat
            if self._has_tube and self._centre_index is not None:
                z = self._centres[self._centre_index]
        result = super().filter(z, u_plan, t_meas, P_est, context)
        action = result.u_safe
        if self._has_tube and result.mode in (FilterMode.NOMINAL, FilterMode.BACKUP_TAIL):
            error = x_hat - z
            track = context.get("track") if context is not None else None
            if isinstance(track, Track):
                length = track.length_m
                error[0] = (error[0] + length / 2) % length - length / 2
            error[2] = (error[2] + pi) % (2 * pi) - pi
            action += self.gain @ error
            if result.mode is FilterMode.NOMINAL:
                # The backend may overwrite its iterates even on a failed solve.
                self._centres[:] = result.predicted_states
                self._centre_index = 1
            elif self._centre_index is not None:
                self._centre_index += 1
        else:
            self._centre_index = None
        np.clip(action, self._lower, self._upper, out=action)
        norm = float(np.linalg.norm(action - u_plan)) if np.isfinite(u_plan).all() else float("inf")
        return replace(
            result,
            intervention_norm=norm,
            intervened=norm > self.config.passthrough_tol,
            total_time_s=monotonic() - start,
        )
