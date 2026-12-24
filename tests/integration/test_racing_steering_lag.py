"""The racing solver's optional steering-lag model against the simulated car."""

from pathlib import Path

import numpy as np
import pytest

from safefilter import FilterConfig
from safefilter.baselines.tube_mpc import TubeMpc
from safefilter.constraints import LowSpeedTerminalSet, TrackCorridor
from safefilter.models import FrenetBicycle, SteeringActuator
from safefilter.sim.plant import RacingPlant
from safefilter.solvers import AcadosRacingBackend
from safefilter.types import FloatArray

pytestmark = pytest.mark.acados

LAG = {"steer_lag_s": 0.05, "steer_rate_max": 0.6}
LOWER, UPPER = np.array([-2500.0, -0.45]), np.array([3000.0, 0.45])
STEPS = FilterConfig(n_fine=10, dt_coarse=0.08).time_steps
PARAMS = np.tile([0.0, 3.9, 3.9], (31, 1))


def make(tmp_path: Path, **options: float) -> AcadosRacingBackend:
    config = FilterConfig(n_fine=10, dt_coarse=0.08, soft_speed_cap_mps=9.2, **options)  # type: ignore[arg-type]
    terminal = LowSpeedTerminalSet(6.5, 0.5, 0.35, mu_min=0.7, kappa_max=0.16)
    return AcadosRacingBackend(
        FrenetBicycle(), TrackCorridor(1.8), terminal, LOWER, UPPER, config, build_dir=tmp_path
    )


def drive_plan(x: FloatArray, angle: float, plan: FloatArray, *, plant_tyres: bool) -> FloatArray:
    """Follow planned wheel angles with real commands; straight road, so Frenet is Cartesian."""
    plant, model = RacingPlant(), FrenetBicycle()
    actuator = SteeringActuator(LAG["steer_lag_s"], LAG["steer_rate_max"])
    state = np.array([*x, angle])
    for (force, target), dt in zip(plan, STEPS, strict=True):
        ticks, begin = round(dt / 0.02), angle
        for j in range(ticks):
            actuator.angle = float(state[6])
            wanted = begin + (target - begin) * (j + 1) / ticks
            command = np.array([force, actuator.command_for(wanted, 0.02)])
            for _ in range(10):
                moved = plant.step(state, command)
                if not plant_tyres:
                    wheel = (state[6] + moved[6]) / 2
                    moved[:6] = model.step(state[:6], np.array([force, wheel]), plant.dt_s)
                state = moved
        angle = target
    return state[:6]


@pytest.fixture(scope="module")
def lag_solver(tmp_path_factory: pytest.TempPathFactory) -> AcadosRacingBackend:
    return make(tmp_path_factory.mktemp("lag"), **LAG)


@pytest.mark.parametrize("angle", [-0.2, 0.0, 0.2])
def test_plan_is_what_the_car_does(lag_solver: AcadosRacingBackend, angle: float) -> None:
    yaw_rate = 8.0 * np.tan(angle) / 2.7
    x = np.array([0.0, 0.3, 0.0, 8.0, 0.6 * yaw_rate, yaw_rate])
    lag_solver.reset_warm_start()
    lag_solver.wheel_angle = angle
    status, states, inputs = lag_solver.solve(
        x, np.array([500.0, angle + 0.01]), np.zeros((31, 2)), PARAMS
    )
    assert status == 0
    turn = np.abs(np.diff(np.r_[angle, inputs[:, 1]]))
    assert (turn <= 0.6 * STEPS + 1e-6).all()
    # With the prediction model's tyres, only the steering model can cause an error.
    end = drive_plan(x, angle, inputs, plant_tyres=False)
    assert abs(end[1] - states[-1, 1]) < 0.01
    assert abs(end[2] - states[-1, 2]) < 0.005
    # The simulated car's different tyres add a little more.
    end = drive_plan(x, angle, inputs, plant_tyres=True)
    assert abs(end[1] - states[-1, 1]) < 0.15


def test_warm_start_keeps_the_turn_rate(lag_solver: AcadosRacingBackend) -> None:
    x, angle = np.array([0.0, -0.5, 0.0, 8.0, 0.0, 0.0]), 0.0
    lag_solver.reset_warm_start()
    for _ in range(12):
        lag_solver.wheel_angle = angle
        status, states, inputs = lag_solver.solve(
            x, np.array([0.0, angle + 0.012]), np.zeros((31, 2)), PARAMS
        )
        assert status == 0
        turn = np.abs(np.diff(np.r_[angle, inputs[:, 1]]))
        assert (turn <= 0.6 * STEPS + 1e-6).all()
        x, angle = states[1].copy(), float(inputs[0, 1])


def test_default_solver_has_no_wheel_angle(tmp_path: Path) -> None:
    solver = make(tmp_path)
    assert solver.wheel_angle is None
    x = np.array([0.0, 0.0, 0.0, 6.0, 0.0, 0.0])
    status, _, inputs = solver.solve(x, np.array([0.0, 0.1]), np.zeros((31, 2)), PARAMS)
    assert status == 0
    np.testing.assert_allclose(inputs[0], [0.0, 0.1], atol=1e-6)  # jumps at once, as before


def test_tube_mpc_rejects_the_option() -> None:
    with pytest.raises(ValueError, match="steering lag"):
        TubeMpc(
            FrenetBicycle(),
            TrackCorridor(1.8),
            LowSpeedTerminalSet(6.5, 0.5, 0.35, mu_min=0.7, kappa_max=0.16),
            lambda x: np.zeros(2),  # type: ignore[arg-type]
            u_lower=LOWER,
            u_upper=UPPER,
            disturbance_bound_m=0.05,
            min_clearance_m=0.5,
            lqr_speed_mps=6.0,
            state_scales=[2.0, 0.25, 0.12, 1.0, 1.0, 0.5],
            input_scales=[1000.0, 0.2],
            config=FilterConfig(**LAG),  # type: ignore[arg-type]
        )
