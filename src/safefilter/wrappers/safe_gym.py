"""Adapt normalized Gymnasium racing actions to physical filter commands."""

from collections import deque
from collections.abc import Callable
from time import monotonic
from typing import Protocol

import numpy as np
from gymnasium import Env, Wrapper, error
from numpy.typing import NDArray

from safefilter.estimation import DelayCompensator, LatencyTracker, RacingEKF
from safefilter.filter import SafetyFilter
from safefilter.models.dynamic_bicycle import DynamicBicycle
from safefilter.models.track import Track
from safefilter.sim.plant import PlantParams, RacingPlant
from safefilter.sim.racing_env import DynamicFialaVehicleEnv
from safefilter.sim.sensors import RacingSensors
from safefilter.types import FilterMode, FilterResult, FloatArray, ReasonCode

_GymArray = NDArray[np.float32]
_Info = dict[str, object]
_PLANT_DT = RacingPlant.dt_s
_EKF_TICKS = round(RacingEKF.dt_s / _PLANT_DT)
_MAX_DELAY_S = 0.068


class _ReceiptTracker(LatencyTracker):
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        super().__init__(window=50, max_delay_s=_MAX_DELAY_S)


class _ReplayBicycle(DynamicBicycle):
    def __init__(self, friction: float | None = None) -> None:
        super().__init__(friction=friction)
        self.jacobians: list[FloatArray] = []

    def step(self, x: FloatArray, u: FloatArray, dt: float) -> FloatArray:
        self.jacobians.append(self.linearize(x, u, dt)[0])
        return super().step(x, u, dt)


class _SensedPlant(RacingPlant):
    def __init__(
        self, params: PlantParams, observe: Callable[[FloatArray, FloatArray], None]
    ) -> None:
        super().__init__(params)
        self._observe = observe

    def step(self, state: FloatArray, command: FloatArray) -> FloatArray:
        next_state = super().step(state, command)
        self._observe(next_state, command)
        return next_state


class RacingEstimation:
    """Run delayed racing sensing on plant ticks and estimate on control ticks.

    Lateral velocity is not measured, so the estimate relies on the tyre model. Set
    ``friction`` to the low grip the filter plans for, or a sliding car looks stable.
    """

    def __init__(self, *, friction: float | None = None) -> None:
        self.tracker = _ReceiptTracker()
        self._model = DynamicBicycle(friction=friction)
        self._replay_model = _ReplayBicycle(friction)
        self._compensated = np.empty(6)
        self._covariance = np.diag(np.square([0.05, 0.05, 0.015, 0.10, 0.10, 0.02]))
        self.ekf = RacingEKF(self._model, np.zeros(6), self._covariance)
        self.set_replay: Callable[[FloatArray, FloatArray], None] | None = None

    def reset(self, env: DynamicFialaVehicleEnv, info: _Info, seed: int | None) -> None:
        """Start a new sensor stream and attach to the inputs actually applied by the plant."""
        state = np.asarray(info["plant_state"], dtype=np.float64)
        delay_ticks, params = info["delay_ticks"], info["plant_params"]
        if not isinstance(delay_ticks, int) or not isinstance(params, PlantParams):
            raise TypeError("racing estimation requires the plant parameters and delay ticks")
        # A zero-delay sensor has neither transport delay nor transport jitter.
        sensor_seed = seed if seed is not None else int(env.np_random.integers(0, 2**63))
        self._sensors = RacingSensors(
            state, seed=sensor_seed, delay_ticks=delay_ticks, jitter_ticks=4 if delay_ticks else 0
        )
        self.tracker.reset()
        if not delay_ticks:
            self.tracker.update(0.0, 0.0)
        self._state = state[:6].copy()
        self._state[4] = 0.0  # lateral velocity is not sensed
        self._posterior = self._covariance
        self.ekf = RacingEKF(self._model, self._state, self._covariance)
        # The input history must cover even the maximum delivery delay plus one control tick.
        self._compensator = DelayCompensator(self._replay_model, RacingEKF.dt_s, 0.24)
        self._last_input = np.zeros(2)
        self._compensator.push(self._last_input, 0.0)
        self._inputs: deque[FloatArray] = deque(maxlen=50)
        self._tick = self._stamp = self._assimilated = 0
        self._measurement = self._state[[0, 1, 2, 3, 5]]
        env._plant = _SensedPlant(params, self._observe)

    @property
    def previous_input(self) -> FloatArray:
        """Return the input most recently applied by the delayed plant."""
        return self._last_input

    def _observe(self, state: FloatArray, command: FloatArray) -> None:
        inputs = self._inputs
        inputs.append(command)
        if not np.array_equal(command, self._last_input):
            self._compensator.push(command, self._tick * _PLANT_DT)
            self._last_input = command
        measurement = self._sensors.sample(state)
        if self._sensors.receipt_ticks is not None:
            stamp, receipt = self._sensors.receipt_ticks
            self._stamp = stamp + 1
            self._measurement = measurement
            self.tracker.update(self._stamp * _PLANT_DT, (receipt + 1) * _PLANT_DT)
        self._tick += 1

    def estimate(self, track: Track) -> tuple[FloatArray, float, FloatArray]:
        """Return compensated Frenet state, host-domain timestamp and Cartesian EKF covariance."""
        if self._stamp > self._assimilated:
            first = self._tick - len(self._inputs)
            stop = self._stamp - first
            commands = list(self._inputs)[max(0, stop - _EKF_TICKS) : stop]
            command = np.mean(commands, axis=0) if commands else np.zeros(2)
            self._state, self._posterior = self.ekf.step(command, self._measurement)
            self._assimilated = self._stamp
        now_s = self._tick * _PLANT_DT
        stamp_s = self._assimilated * _PLANT_DT
        predicted_s = min(now_s, stamp_s + self.tracker.tau_hat_s)
        self._replay_model.jacobians.clear()
        state = self._compensator.predict(self._state, stamp_s, predicted_s, self._compensated)
        if self.set_replay is not None:
            self.set_replay(state, np.asarray(self._replay_model.jacobians).reshape(-1, 6, 6))
        pose = track.cartesian_to_frenet(*map(float, state[:3]))
        # The filter's freshness guard uses wall monotonic time, not the simulation clock.
        return np.array([*pose, *state[3:]]), monotonic() - (now_s - predicted_s), self._posterior


class _RacingFilter(Protocol):
    def reset(self, x0: FloatArray) -> None: ...

    def filter(
        self, *, x_hat: FloatArray, u_plan: FloatArray, t_meas: float, context: _Info
    ) -> FilterResult: ...


class _EstimatedRacingFilter(_RacingFilter, Protocol):
    def filter(
        self,
        *,
        x_hat: FloatArray,
        u_plan: FloatArray,
        t_meas: float,
        context: _Info,
        P_est: FloatArray | None = None,
    ) -> FilterResult: ...


class SafeGymWrapper(
    Wrapper[_GymArray, _GymArray, _GymArray, _GymArray]  # type: ignore[misc, unused-ignore]
):
    """Apply a safety filter to Gym actions or record B0 pass-through results."""

    def __init__(
        self,
        env: Env[_GymArray, _GymArray],
        filter: _RacingFilter | None = None,
        *,
        estimation: RacingEstimation | None = None,
        estimated_filter: _EstimatedRacingFilter | None = None,
    ) -> None:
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
        if estimation is not None and (
            not isinstance(racing, DynamicFialaVehicleEnv)
            or estimated_filter is None
            or filter is not None
        ):
            raise ValueError("estimation must use a racing environment and covariance-aware filter")
        if estimation is None and estimated_filter is not None:
            raise ValueError("estimated_filter must be paired with estimation")
        self._estimation = estimation
        self._estimated_filter = estimated_filter
        self._filter = estimated_filter if estimated_filter is not None else filter
        self._measurement: tuple[FloatArray, float] | None = None
        self._stage_times = (
            np.concatenate(([0.0], np.cumsum(self._filter.config.time_steps)))
            if isinstance(self._filter, SafetyFilter)
            else None
        )

    def reset(
        self, *, seed: int | None = None, options: _Info | None = None
    ) -> tuple[_GymArray, _Info]:
        """Start the environment and filter from the same Frenet state."""
        obs, info = self.env.reset(seed=seed, options=options)
        if self._estimation is not None:
            racing = self.env.unwrapped
            assert isinstance(racing, DynamicFialaVehicleEnv)
            self._estimation.reset(racing, info, seed)
            x_hat, t_meas, _ = self._estimation.estimate(self._track)
            self._measurement = x_hat, t_meas
        else:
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
        covariance = None
        if self._estimation is not None:
            x_hat, t_meas, covariance = self._estimation.estimate(self._track)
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
            if self._estimated_filter is not None:
                result = self._estimated_filter.filter(
                    x_hat=x_hat, u_plan=u_plan, t_meas=t_meas, context=context, P_est=covariance
                )
            else:
                result = self._filter.filter(
                    x_hat=x_hat, u_plan=u_plan, t_meas=t_meas, context=context
                )

        obs, reward, terminated, truncated, info = self.env.step(
            (result.u_safe / self._scale).astype(np.float32)
        )
        if self._estimation is None:
            self._measurement = np.array(info["frenet_state"], dtype=np.float64), monotonic()
        return (
            obs,
            float(reward),
            terminated,
            truncated,
            {
                **info,
                "filter": result,
                "filter_x_hat": x_hat,
                "filter_t_meas": t_meas,
            },
        )
