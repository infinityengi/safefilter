"""Shared types: filter modes, results and the Protocols the swappable parts implement.

Every component talks through these Protocols and frozen dataclasses so that
models, tightening rules, solver backends and backup controllers can be built and
tested in isolation (see ``docs/design/spec.md`` §Architecture).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class FilterMode(enum.IntEnum):
    """Runtime mode of the safety filter; the value equals the backup tier.

    NOMINAL      tier 0: OCP solved, first input applied.
    BACKUP_TAIL  tier 1: shifted previous plan (+ feedback) while re-solving.
    TERMINAL     tier 2: terminal / centreline-brake controller.
    STOP         tier 3: hard emergency stop (NaN, stale estimate, divergence).
    """

    NOMINAL = 0
    BACKUP_TAIL = 1
    TERMINAL = 2
    STOP = 3


class ReasonCode(enum.Enum):
    """Why the supervisor is in its current mode. Logged on every transition."""

    OK = "ok"
    SOLVER_FAILED = "solver_failed"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    RESIDUAL_TOO_LARGE = "residual_too_large"
    SLACK_TOO_LARGE = "slack_too_large"
    PLAN_EXHAUSTED = "plan_exhausted"
    LOW_CERTAINTY = "low_certainty"
    STALE_ESTIMATE = "stale_estimate"
    NAN_INPUT = "nan_input"
    RECOVERED = "recovered"


@dataclass(frozen=True)
class FilterResult:
    """Output of one :meth:`safefilter.SafetyFilter.filter` call.

    Attributes
    ----------
    u_safe
        Filtered input, shape ``(n_u,)``. Always finite and inside input bounds.
    mode
        Supervisor mode that produced ``u_safe``.
    reason
        Reason code for the current mode.
    intervened
        ``True`` if ``||u_safe - u_plan||_R`` exceeds the pass-through tolerance.
    intervention_norm
        Weighted norm ``||u_safe - u_plan||_R``.
    solver_status
        Raw backend status (acados: 0 = success). ``-1`` if the solver was not called.
    solve_time_s
        Wall-clock time of the OCP solve in seconds.
    total_time_s
        Wall-clock time of the whole ``filter`` call in seconds.
    min_certainty
        Minimum UPSi certainty ``tr(G)/n`` along the horizon (1.0 if unused).
    predicted_states
        Nominal predicted trajectory, shape ``(N + 1, n_x)``.
    margins
        Per-stage, per-constraint tightening margins, shape ``(N + 1, n_c)``.
    extra
        Free-form diagnostics (kept small; not used in the control path).
    """

    u_safe: FloatArray
    mode: FilterMode
    reason: ReasonCode
    intervened: bool
    intervention_norm: float
    solver_status: int
    solve_time_s: float
    total_time_s: float
    min_certainty: float
    predicted_states: FloatArray
    margins: FloatArray
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class DynamicsModel(Protocol):
    """Nominal (physics) prediction model used inside the OCP.

    Implementations: kinematic/dynamic single-track (M2), differential drive (M11),
    double integrator and pendulum (M1, M3).
    """

    name: str
    n_x: int
    n_u: int

    def casadi_dynamics(self) -> tuple[Any, Any, Any, Any]:
        """Return ``(x_sym, u_sym, p_sym, x_next_or_xdot_expr)`` as CasADi expressions."""
        ...

    def step(self, x: FloatArray, u: FloatArray, dt: float) -> FloatArray:
        """Integrate one step with NumPy (RK4); used by simulators and tests."""
        ...

    def linearize(self, x: FloatArray, u: FloatArray, dt: float) -> tuple[FloatArray, FloatArray]:
        """Return discrete-time Jacobians ``(A, B)`` at ``(x, u)``."""
        ...


@runtime_checkable
class TighteningModule(Protocol):
    """One uncertainty source that produces per-stage constraint back-offs.

    Implementations (M7, M8): ensemble tube, latency margin, estimator covariance.
    """

    name: str
    enabled: bool

    def margins(
        self,
        predicted_states: FloatArray,
        predicted_inputs: FloatArray,
        constraint_gradients: FloatArray,
        P0: FloatArray | None,
    ) -> FloatArray:
        """Return non-negative margins with shape ``(N + 1, n_c)``."""
        ...


@runtime_checkable
class SolverBackend(Protocol):
    """Compiled OCP backend (acados in production, CasADi/IPOPT for reference)."""

    def solve(
        self,
        x0: FloatArray,
        u_plan: FloatArray,
        margins: FloatArray,
        params: FloatArray | None = None,
    ) -> tuple[int, FloatArray, FloatArray]:
        """Solve once; return ``(status, X (N+1, n_x), U (N, n_u))``."""
        ...


@runtime_checkable
class BackupController(Protocol):
    """Terminal / emergency controller used when the OCP cannot be trusted."""

    def __call__(self, x: FloatArray) -> FloatArray:
        """Return a safe input for state ``x``."""
        ...
