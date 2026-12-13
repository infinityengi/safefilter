"""The :class:`SafetyFilter` orchestrator (implemented in milestone M1, extended in M7/M8)."""

from __future__ import annotations

from collections.abc import Sequence

from safefilter.config import FilterConfig
from safefilter.types import (
    BackupController,
    DynamicsModel,
    FilterResult,
    FloatArray,
    SolverBackend,
    TighteningModule,
)


class SafetyFilter:
    """Minimally modify a proposed input so that hard constraints keep holding.

    Solves the Wabersich-Zeilinger predictive safety filter problem
    ``min ||u_0 - u_plan||_R^2`` subject to the (tightened) constraints and a terminal
    safe set, then passes the result through the backup supervisor.

    Parameters
    ----------
    model
        Nominal prediction model.
    solver
        Compiled OCP backend.
    backup
        Terminal / emergency controller.
    tightening
        Uncertainty sources that add per-stage margins (empty = nominal PSF).
    config
        Filter settings.
    """

    def __init__(
        self,
        model: DynamicsModel,
        solver: SolverBackend,
        backup: BackupController,
        tightening: Sequence[TighteningModule] = (),
        config: FilterConfig | None = None,
    ) -> None:
        self.model = model
        self.solver = solver
        self.backup = backup
        self.tightening = tuple(tightening)
        self.config = config if config is not None else FilterConfig()

    def reset(self, x0: FloatArray) -> None:
        """Clear warm starts, buffers and supervisor state."""
        raise NotImplementedError("M1: see docs/roadmap/M01-toy-psf.md")

    def filter(
        self,
        x_hat: FloatArray,
        u_plan: FloatArray,
        t_meas: float,
        P_est: FloatArray | None = None,
        context: dict[str, object] | None = None,
    ) -> FilterResult:
        """Return a safe input close to ``u_plan``.

        Parameters
        ----------
        x_hat
            Estimated state at measurement time ``t_meas``.
        u_plan
            Input proposed by the (unverified) planner.
        t_meas
            Measurement timestamp [s] on the filter's monotonic clock; used for
            delay compensation and staleness checks.
        P_est
            Estimator covariance of ``x_hat`` (enables estimator tightening).
        context
            Time-varying problem data, e.g. local track curvature or obstacles.
        """
        raise NotImplementedError("M1: see docs/roadmap/M01-toy-psf.md")
