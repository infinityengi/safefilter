"""Adapt normalized Gymnasium racing actions to physical filter commands."""

from time import monotonic
from typing import Protocol

import numpy as np
from gymnasium import Env, Wrapper, error
from numpy.typing import NDArray

from safefilter.filter import SafetyFilter
from safefilter.models.track import Track
from safefilter.types import FilterMode, FilterResult, FloatArray, ReasonCode

_GymArray = NDArray[np.float32]
_Info = dict[str, object]


class _RacingFilter(Protocol):
    def reset(self, x0: FloatArray) -> None: ...

    def filter(
        self, *, x_hat: FloatArray, u_plan: FloatArray, t_meas: float, context: _Info
    ) -> FilterResult: ...


class SafeGymWrapper(
    Wrapper[_GymArray, _GymArray, _GymArray, _GymArray]  # type: ignore[misc, unused-ignore]
):
    """Apply a safety filter to Gym actions or record B0 pass-through results."""

    def __init__(self, env: Env[_GymArray, _GymArray], filter: _RacingFilter | None = None) -> None:
        """Wrap an environment exposing a track and normalized racing controls."""
        super().__init__(env)
        racing = env.unwrapped
        track = getattr(racing, "track", None)
        if not isinstance(track, Track):
            raise TypeError("env must expose a Track")
        self._track = track
        scale = np.asarray(getattr(racing, "action_scale", None), dtype=np.float64)
        if scale.shape != (2,) or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("env.action_scale must contain positive finite drive and steer scales")
        self._scale = scale
        self._filter = filter
        self._measurement: tuple[FloatArray, float] | None = None
        self._stage_times = (
            np.concatenate(([0.0], np.cumsum(filter.config.time_steps)))
            if isinstance(filter, SafetyFilter)
            else None
        )

    def reset(
        self, *, seed: int | None = None, options: _Info | None = None
    ) -> tuple[_GymArray, _Info]:
        """Start the environment and filter from the same Frenet state."""
        obs, info = self.env.reset(seed=seed, options=options)
        x_hat = np.array(info["frenet_state"], dtype=np.float64)
        self._measurement = x_hat, monotonic()
        if self._filter is not None:
            self._filter.reset(x_hat)
        return obs, info

    def step(self, action: _GymArray) -> tuple[_GymArray, float, bool, bool, _Info]:
        """Filter the command using the latest measurement and attach its diagnostics."""
        if self._measurement is None:
            raise error.ResetNeeded("reset must be called before step")
        u_plan = np.asarray(action, dtype=np.float64)
        if u_plan.shape != (2,) or not np.isfinite(u_plan).all() or (np.abs(u_plan) > 1).any():
            raise ValueError("action must be a finite (drive, steer) pair in [-1, 1]")
        u_plan = u_plan * self._scale
        x_hat, t_meas = self._measurement
        if self._filter is None:
            result = FilterResult(
                u_safe=u_plan,
                mode=FilterMode.NOMINAL,
                reason=ReasonCode.OK,
                intervened=False,
                intervention_norm=0.0,
                solver_status=-1,
                solve_time_s=0.0,
                total_time_s=0.0,
                min_certainty=1.0,
                predicted_states=np.empty((0, x_hat.size)),
                margins=np.empty((0, 2)),
            )
        else:
            context: _Info = {"track": self._track}
            if self._stage_times is not None:
                # Preview the corridor at the current longitudinal speed over the OCP grid.
                positions = x_hat[0] + max(0.0, x_hat[3]) * self._stage_times
                context["params"] = np.array(
                    [(self._track.curvature(s), *self._track.widths(s)) for s in positions]
                )
            result = self._filter.filter(x_hat=x_hat, u_plan=u_plan, t_meas=t_meas, context=context)

        obs, reward, terminated, truncated, info = self.env.step(
            (result.u_safe / self._scale).astype(np.float32)
        )
        self._measurement = np.array(info["frenet_state"], dtype=np.float64), monotonic()
        return obs, float(reward), terminated, truncated, {**info, "filter": result}
