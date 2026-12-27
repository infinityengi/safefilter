"""The racing solver's optional steering-lag model against the simulated car."""

from pathlib import Path
from time import monotonic, sleep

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


def make(tmp_path: Path, friction: float | None = None, **options: float) -> AcadosRacingBackend:
    config = FilterConfig(n_fine=10, dt_coarse=0.08, soft_speed_cap_mps=9.2, **options)  # type: ignore[arg-type]
    terminal = LowSpeedTerminalSet(6.5, 0.5, 0.35, mu_min=0.7, kappa_max=0.16)
    return AcadosRacingBackend(
        FrenetBicycle(friction=friction),
        TrackCorridor(1.8),
        terminal,
        LOWER,
        UPPER,
        config,
        build_dir=tmp_path,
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


@pytest.mark.parametrize(
    ("x", "u_plan", "wheel", "widths", "curvature"),
    [
        ([0.0, -0.73, -0.03, 7.51, 0.10, 0.16], [-30.0, 0.052], 0.064, [3.9, 3.5], 0.023),
        ([0.0, -0.72, -0.02, 7.41, 0.11, 0.15], [260.0, 0.049], 0.061, [4.2, 4.0], 0.024),
        ([0.0, -0.76, -0.03, 7.50, 0.19, 0.20], [0.0, 0.054], 0.066, [4.2, 4.0], 0.024),
        ([0.0, -0.74, -0.03, 7.49, 0.09, 0.12], [20.0, 0.037], 0.049, [4.0, 3.6], 0.023),
    ],
)
def test_plan_ending_on_the_terminal_limit_converges(
    lag_solver: AcadosRacingBackend,
    x: list[float],
    u_plan: list[float],
    wheel: float,
    widths: list[float],
    curvature: float,
) -> None:
    """Rounded from recorded Hockenheim solves whose force plan never settled (D46)."""
    lag_solver.reset_warm_start()
    lag_solver.wheel_angle = wheel
    status, states, _ = lag_solver.solve(
        np.array(x),
        np.array(u_plan),
        np.zeros((31, 2)),
        np.tile([curvature, *widths], (31, 1)),
    )
    assert status == 0
    assert abs(states[-1, 1]) <= 0.5 + 1e-8


@pytest.mark.parametrize(
    ("x", "u_plan", "wheel", "widths", "curvature"),
    [
        ([0.0, 3.55, 0.11, 7.47, -0.15, -0.13], [-1000.0, -0.037], -0.049, [5.1, 5.5], -0.021),
        ([0.0, 0.63, 0.23, 9.07, -0.22, -0.17], [4320.0, -0.072], -0.084, [5.2, 5.8], -0.039),
        ([0.0, 0.38, -0.55, 8.17, 0.38, 0.59], [-3600.0, 0.162], 0.174, [6.0, 5.6], 0.042),
        ([0.0, -0.41, -0.02, 9.29, 0.01, 0.0], [4630.0, -0.008], 0.004, [5.1, 5.5], 0.0),
    ],
)
def test_plan_just_outside_the_terminal_limit_converges(
    lag_solver: AcadosRacingBackend,
    x: list[float],
    u_plan: list[float],
    wheel: float,
    widths: list[float],
    curvature: float,
) -> None:
    """Rounded from recorded Catalunya and Spielberg solves that ran out of iterations (D47)."""
    lag_solver.reset_warm_start()
    lag_solver.wheel_angle = wheel
    status, states, _ = lag_solver.solve(
        np.array(x), np.array(u_plan), np.zeros((31, 2)), np.tile([curvature, *widths], (31, 1))
    )
    assert status == 0
    end = states[-1, 1:4]
    assert (np.abs(end[:2]) <= np.array([0.5, 0.35]) + 1e-8).all()
    assert end[2] <= 6.5 + 1e-8


@pytest.fixture(scope="module")
def low_grip_solver(tmp_path_factory: pytest.TempPathFactory) -> AcadosRacingBackend:
    return make(tmp_path_factory.mktemp("low_grip"), friction=0.65, **LAG)


@pytest.mark.parametrize(
    ("x", "u_plan", "wheel", "widths", "curvature"),
    [
        ([0.0, 2.77, 0.02, 7.42, -0.06, -0.07], [3020.0, -0.041], -0.053, [5.1, 5.3], -0.009),
        ([0.0, 0.36, 0.44, 8.04, -0.13, -0.64], [4360.0, -0.235], -0.247, [5.0, 5.4], -0.033),
        ([0.0, -2.85, 0.13, 8.12, 0.39, 0.69], [4930.0, 0.223], 0.235, [8.2, 7.9], 0.072),
        ([0.0, 3.13, 0.04, 9.2, -0.1, -0.07], [3170.0, -0.021], -0.033, [5.1, 5.5], -0.012),
    ],
)
def test_low_grip_plan_on_the_terminal_limit_converges(
    low_grip_solver: AcadosRacingBackend,
    x: list[float],
    u_plan: list[float],
    wheel: float,
    widths: list[float],
    curvature: float,
) -> None:
    """Rounded from recorded low-grip solves that hopped around the terminal corner (D49)."""
    low_grip_solver.reset_warm_start()
    low_grip_solver.wheel_angle = wheel
    params = np.tile([curvature, *widths], (31, 1))
    start = np.array(x)
    status, states, inputs = low_grip_solver.solve(
        start, np.array(u_plan), np.zeros((31, 2)), params
    )
    assert status == 0
    assert low_grip_solver.max_slack <= 1e-6
    end = states[-1, 1:4]
    assert (np.abs(end[:2]) <= np.array([0.5, 0.35]) + 1e-8).all()
    assert end[2] <= 6.5 + 1e-8
    # The looser settling test must not loosen the dynamics: replay the plan on the model.
    model, state, angle = FrenetBicycle(curvature, friction=0.65), start, wheel
    for (force, target), dt, planned in zip(inputs, STEPS, states[1:], strict=True):
        assert abs(target - angle) <= 0.6 * dt + 1e-6
        for j in range(20):
            wheel_now = angle + (target - angle) * (j + 0.5) / 20
            state = model.step(state, np.array([force, wheel_now]), dt / 20)
        angle = target
        assert abs(state[1] - planned[1]) < 0.01


def rear_slip(states: FloatArray) -> FloatArray:
    return np.abs(states[:, 4] - 1.45 * states[:, 5]) / (states[:, 3] + 0.5)


# Rounded from recorded drives where the solver used to accept a plan that slid.
SLIDING = [
    ([0.0, 2.9, -0.33, 9.25, 0.28, 0.34], [4620.0, 0.119], 0.12, [6.0, 5.0], 0.074),
    ([0.0, -0.62, -0.3, 9.22, 0.24, 0.3], [3850.0, 0.086], 0.098, [6.8, 6.8], 0.016),
    ([0.0, 3.31, -0.24, 9.27, 0.22, 0.24], [4670.0, 0.098], 0.086, [5.8, 5.1], 0.06),
    ([0.0, -2.37, -0.13, 9.25, 0.22, 0.32], [1790.0, 0.104], 0.116, [7.1, 6.9], 0.003),
]


@pytest.mark.parametrize(("x", "u_plan", "wheel", "widths", "curvature"), SLIDING)
def test_low_grip_plan_does_not_slide(
    low_grip_solver: AcadosRacingBackend,
    x: list[float],
    u_plan: list[float],
    wheel: float,
    widths: list[float],
    curvature: float,
) -> None:
    """The terminal box ignores sideways speed, so only this limit stops a slide (D49)."""
    low_grip_solver.reset_warm_start()
    low_grip_solver.wheel_angle = wheel
    status, states, _ = low_grip_solver.solve(
        np.array(x), np.array(u_plan), np.zeros((31, 2)), np.tile([curvature, *widths], (31, 1))
    )
    assert status == 0
    assert low_grip_solver.max_slack <= 1e-6
    assert rear_slip(states[1:]).max() <= 0.105


def test_a_car_already_sliding_gets_a_plan_that_slides_no_more(
    low_grip_solver: AcadosRacingBackend,
) -> None:
    """No plan can get such a car under the limit at once, so demanding that finds none."""
    x = np.array([0.0, 0.0, 0.05, 8.0, -0.5, 0.6])
    slip_now = rear_slip(x[None])[0]
    assert slip_now > 0.15
    low_grip_solver.reset_warm_start()
    low_grip_solver.wheel_angle = 0.05
    status, states, _ = low_grip_solver.solve(
        x, np.array([3000.0, 0.06]), np.zeros((31, 2)), PARAMS
    )
    assert status == 0
    assert rear_slip(states[1:]).max() <= slip_now + 0.005
    # The next solve starts below the limit and must use the ordinary one again.
    test_low_grip_plan_does_not_slide(low_grip_solver, *SLIDING[0])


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


def test_solver_gives_up_before_the_step_must_end(
    lag_solver: AcadosRacingBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    x, u = np.array([0.0, 0.3, 0.0, 8.0, 0.0, 0.0]), np.array([500.0, 0.0])
    lag_solver.reset_warm_start()
    lag_solver.wheel_angle = 0.0
    calls = []

    def never_converges() -> tuple[int, bool]:
        calls.append(None)
        sleep(0.05)
        return 0, False

    monkeypatch.setattr(lag_solver, "_iterate_once", never_converges)
    monkeypatch.setattr(lag_solver, "stop_at", monotonic() + 0.18)
    assert lag_solver.solve(x, u, np.zeros((31, 2)), PARAMS)[0] == 7
    assert monotonic() < lag_solver.stop_at
    assert 1 <= len(calls) <= 3

    monkeypatch.setattr(lag_solver, "stop_at", None)
    calls.clear()
    assert lag_solver.solve(x, u, np.zeros((31, 2)), PARAMS)[0] == 2
    assert len(calls) > 3
    monkeypatch.undo()
    assert lag_solver.solve(x, u, np.zeros((31, 2)), PARAMS)[0] == 0
