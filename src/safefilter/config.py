"""Filter configuration.

Defaults follow the build plan (``docs/design/spec.md`` §Tunable defaults). They are
starting points to tune, not validated values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from safefilter.types import FloatArray

SolverMode = Literal["SQP_RTI", "SQP"]
CombinationMode = Literal["quadrature", "minkowski"]


@dataclass(frozen=True)
class FilterConfig:
    """Configuration of :class:`safefilter.SafetyFilter`.

    The horizon has ``n_fine`` steps of ``dt_fine`` followed by
    ``horizon - n_fine`` steps of ``dt_coarse`` (non-uniform shooting grid).
    Set ``n_fine == horizon`` for a uniform grid. With ``max_estimate_age_s=None``,
    measurements expire after one control interval (the first shooting step).

    Set ``steer_lag_s`` and ``steer_rate_max`` (rad/s) together to plan the wheel
    angle a lagging, rate-limited steering actuator can reach. By default the
    prediction model turns the wheels instantly.

    With that model, ``lateral_margin_rate`` (m/s) widens the racing back-off from both
    track edges in proportion to look-ahead time, as the prediction error grows.
    ``lateral_margin_m`` adds a fixed back-off to it: 0.6 m unless set, and none without
    the steering model. With 0, a driver can hold the car within centimetres of the edge.
    ``rear_slip_max`` (rad, about 0.1 unless set) limits planned sideways slip at the rear
    axle, also only with that model. Without it, plans may slide as long as they end inside
    the terminal set, which ignores sideways speed. Once the car itself slips more than
    that, the backup controller drives until it no longer does.

    ``steer_in_stop`` lets STOP use the backup's ordinary feedback while the current
    estimate is fresh and valid, for example after low certainty. For a car, use it only
    with a backup that keeps combined steering and braking within the available grip.
    """

    horizon: int = 30
    n_fine: int = 15
    dt_fine: float = 0.02
    dt_coarse: float = 0.06
    solver_mode: SolverMode = "SQP_RTI"
    deadline_s: float = 0.008
    use_ensemble_tightening: bool = True
    use_latency_tightening: bool = True
    use_estimation_tightening: bool = True
    use_certainty_constraint: bool = True
    certainty_threshold: float = 0.35
    confidence_level: float = 0.95
    combination_mode: CombinationMode = "quadrature"
    passthrough_tol: float = 1e-6
    recover_after_k_solves: int = 3
    max_estimate_age_s: float | None = None
    certainty_min: float | None = None  # If unset, use the existing certainty_threshold.
    low_certainty_steps: int = 1
    soft_speed_cap_mps: float | None = None
    steer_lag_s: float | None = None
    steer_rate_max: float | None = None
    lateral_margin_rate: float = 0.0
    lateral_margin_m: float | None = None
    rear_slip_max: float | None = None
    steer_in_stop: bool = False

    def __post_init__(self) -> None:
        """Validate ranges; raise ``ValueError`` on inconsistent settings."""
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if not 0 <= self.n_fine <= self.horizon:
            raise ValueError(f"n_fine must be in [0, horizon], got {self.n_fine}")
        if not np.isfinite(self.dt_fine) or self.dt_fine <= 0:
            raise ValueError("dt_fine must be finite and > 0")
        if not np.isfinite(self.dt_coarse) or self.dt_coarse <= 0:
            raise ValueError("dt_coarse must be finite and > 0")
        if not np.isfinite(self.deadline_s) or self.deadline_s <= 0:
            raise ValueError("deadline_s must be finite and > 0")
        if not np.isfinite(self.passthrough_tol) or self.passthrough_tol < 0:
            raise ValueError("passthrough_tol must be finite and >= 0")
        if not 0.0 <= self.certainty_threshold <= 1.0:
            raise ValueError("certainty_threshold must be in [0, 1]")
        if self.certainty_min is not None and not 0.0 <= self.certainty_min <= 1.0:
            raise ValueError("certainty_min must be in [0, 1]")
        if type(self.low_certainty_steps) is not int or self.low_certainty_steps < 1:
            raise ValueError("low_certainty_steps must be a positive integer")
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be in (0, 1)")
        if self.recover_after_k_solves < 1:
            raise ValueError("recover_after_k_solves must be >= 1")
        if self.max_estimate_age_s is not None and not (
            np.isfinite(self.max_estimate_age_s) and self.max_estimate_age_s > 0
        ):
            raise ValueError("max_estimate_age_s must be finite and positive")
        if self.soft_speed_cap_mps is not None and not (
            np.isfinite(self.soft_speed_cap_mps) and self.soft_speed_cap_mps > 0
        ):
            raise ValueError("soft_speed_cap_mps must be finite and positive")
        steering = (self.steer_lag_s, self.steer_rate_max)
        if steering != (None, None) and not all(
            v is not None and np.isfinite(v) and v > 0 for v in steering
        ):
            raise ValueError("steer_lag_s and steer_rate_max must both be finite and positive")
        if not np.isfinite(self.lateral_margin_rate) or self.lateral_margin_rate < 0:
            raise ValueError("lateral_margin_rate must be finite and >= 0")
        if self.lateral_margin_rate > 0 and self.steer_rate_max is None:
            raise ValueError("lateral_margin_rate needs steer_lag_s and steer_rate_max")
        if self.lateral_margin_m is not None:
            if not np.isfinite(self.lateral_margin_m) or self.lateral_margin_m < 0:
                raise ValueError("lateral_margin_m must be finite and >= 0")
            if self.lateral_margin_m > 0 and self.steer_rate_max is None:
                raise ValueError("lateral_margin_m needs steer_lag_s and steer_rate_max")
        if self.rear_slip_max is not None:
            if not np.isfinite(self.rear_slip_max) or self.rear_slip_max <= 0:
                raise ValueError("rear_slip_max must be finite and positive")
            if self.steer_rate_max is None:
                raise ValueError("rear_slip_max needs steer_lag_s and steer_rate_max")

    @property
    def edge_margin_m(self) -> float:
        """Fixed racing back-off in use, after applying the default."""
        if self.lateral_margin_m is not None:
            return self.lateral_margin_m
        return 0.0 if self.steer_rate_max is None else 0.6

    @property
    def rear_slip_limit(self) -> float | None:
        """Rear slip limit in use, after applying the default; None means no limit."""
        if self.rear_slip_max is not None:
            return self.rear_slip_max
        return None if self.steer_rate_max is None else 0.1

    @property
    def time_steps(self) -> FloatArray:
        """Shooting interval lengths, shape ``(horizon,)``."""
        steps = np.full(self.horizon, self.dt_coarse, dtype=np.float64)
        steps[: self.n_fine] = self.dt_fine
        return steps

    @property
    def horizon_s(self) -> float:
        """Total prediction horizon in seconds."""
        return float(self.time_steps.sum())
