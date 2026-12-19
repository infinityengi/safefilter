"""Optional Gymnasium environment for the ground-truth Fiala racing plant."""

from pathlib import Path

import numpy as np
from gymnasium import Env, error, spaces
from numpy.typing import NDArray

from safefilter.constraints.corridor import TrackCorridor
from safefilter.models.track import Track
from safefilter.sim.plant import PlantParams, RacingPlant
from safefilter.sim.sensors import DelayFIFO
from safefilter.types import FloatArray

_GymArray = NDArray[np.float32]
_CONTROL_SUBSTEPS = 10
_PREVIEW_OFFSETS_M = range(5, 41, 5)
_ACTION_CHANGE_WEIGHT = 0.01
_OFF_TRACK_PENALTY = 0.2


def _synthetic_track() -> Track:
    angle = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    return Track(np.column_stack((50 * np.cos(angle), 50 * np.sin(angle), np.full((64, 2), 5.0))))


def _default_track() -> Track:
    path = Path("data/tracks/Spielberg.csv")
    return Track.from_csv(path) if path.is_file() else _synthetic_track()


class DynamicFialaVehicleEnv(Env[_GymArray, _GymArray]):  # type: ignore[misc, unused-ignore]
    """Run the Fiala plant at 500 Hz with a 50 Hz driver and delayed actuation.

    Actions are normalized ``[drive, steer]``; multiply by ``action_scale``
    for rear wheel force (N) and commanded steering angle (rad). Observations
    hold ``[v_x, v_y, yaw_rate, n, heading_error, steer_prev, drive_prev,
    actual_steer]``, then eight curvatures and eight full track widths at
    5 m intervals ahead. Previous commands are normalized. Off-track states
    only incur a reward penalty; use Gymnasium's TimeLimit for a fixed horizon.
    """

    action_scale = (5000.0, 0.45)
    control_dt_s = _CONTROL_SUBSTEPS * RacingPlant.dt_s

    def __init__(self, track: Track | None = None, *, vehicle_width_m: float = 1.8) -> None:
        """Use the supplied closed track, local Spielberg CSV, or a synthetic circle."""
        super().__init__()
        self.track = track if track is not None else _default_track()
        self._corridor = TrackCorridor(vehicle_width_m)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(24,), dtype=np.float32)
        self._delay: DelayFIFO | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[_GymArray, dict[str, object]]:
        """Sample an episode; optionally start at a given Cartesian ``initial_state`` (7,)."""
        super().reset(seed=seed)
        if options is not None and "initial_state" in options:
            state = np.array(options["initial_state"], dtype=np.float64, copy=True)
            if state.shape != (7,) or not np.isfinite(state).all() or abs(state[6]) >= np.pi / 2:
                raise ValueError("initial_state must contain seven finite values and valid steer")
        else:
            state = np.array([*self.track.frenet_to_cartesian(0.0, 0.0, 0.0), 5.0, 0.0, 0.0, 0.0])
        # Gymnasium seeds this Generator with the same PCG64 stream as default_rng(seed).
        rng = self.np_random
        nominal = PlantParams()
        self._params = PlantParams(
            mass_kg=nominal.mass_kg * rng.uniform(0.85, 1.15),
            yaw_inertia_kgm2=nominal.yaw_inertia_kgm2 * rng.uniform(0.85, 1.15),
            friction=rng.uniform(0.65, 1.15),
            front_stiffness_n_per_rad=nominal.front_stiffness_n_per_rad * rng.uniform(0.8, 1.2),
            rear_stiffness_n_per_rad=nominal.rear_stiffness_n_per_rad * rng.uniform(0.8, 1.2),
        )
        self._plant = RacingPlant(self._params)
        self._delay_ticks = _CONTROL_SUBSTEPS * int(rng.integers(0, 4))
        self._previous_action = np.zeros(2, dtype=np.float64)
        self._delay = DelayFIFO(
            self._previous_action,
            delay_ticks=self._delay_ticks,
            jitter_ticks=4,
            seed=int(rng.integers(0, 2**63)),
        )
        self._state = state
        self._frenet = self._project()
        return self._observation(), self._info(self._off_track())

    def step(self, action: _GymArray) -> tuple[_GymArray, float, bool, bool, dict[str, object]]:
        """Apply a normalized action, advancing the delayed plant for 20 ms."""
        if self._delay is None:
            raise error.ResetNeeded("reset must be called before step")
        current = np.array(action, dtype=np.float64, copy=True)
        if current.shape != (2,) or not np.isfinite(current).all() or (np.abs(current) > 1).any():
            raise ValueError("action must be a finite (drive, steer) pair in [-1, 1]")
        command = current * self.action_scale
        for _ in range(_CONTROL_SUBSTEPS):
            self._state = self._plant.step(self._state, self._delay.push(command))

        previous_s = float(self._frenet[0])
        self._frenet = self._project()
        length = self.track.length_m
        progress = (float(self._frenet[0]) - previous_s + length / 2) % length - length / 2
        change = current - self._previous_action
        self._previous_action = current
        off_track = self._off_track()
        reward = progress - _ACTION_CHANGE_WEIGHT * float(change @ change)
        if off_track:
            reward -= _OFF_TRACK_PENALTY
        return self._observation(), reward, False, False, self._info(off_track, progress)

    def _project(self) -> FloatArray:
        x, y, heading = map(float, self._state[:3])
        return np.array([*self.track.cartesian_to_frenet(x, y, heading), *self._state[3:6]])

    def _off_track(self) -> bool:
        widths = np.asarray(self.track.widths(float(self._frenet[0])))
        return not self._corridor.contains(self._frenet, widths)

    def _observation(self) -> _GymArray:
        s, n, heading_error, vx, vy, yaw_rate = self._frenet
        drive, steer = self._previous_action
        preview = [float(s) + offset for offset in _PREVIEW_OFFSETS_M]
        return np.array(
            [
                vx,
                vy,
                yaw_rate,
                n,
                heading_error,
                steer,
                drive,
                self._state[6],
                *(self.track.curvature(point) for point in preview),
                *(sum(self.track.widths(point)) for point in preview),
            ],
            dtype=np.float32,
        )

    def _info(self, off_track: bool, progress_m: float = 0.0) -> dict[str, object]:
        return {
            "plant_state": self._state.copy(),
            "frenet_state": self._frenet.copy(),
            "off_track": off_track,
            "progress_m": progress_m,
            "plant_params": self._params,
            "delay_ticks": self._delay_ticks,
        }
