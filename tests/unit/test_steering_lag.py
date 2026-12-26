"""Optional steering-lag model: actuator, configuration and filter conversion."""

from time import monotonic

import numpy as np
import pytest
from tests.unit.test_ensemble_tube import LinearCar

from safefilter import FilterConfig, FilterMode, SafetyFilter
from safefilter.models import SteeringActuator
from safefilter.sim.plant import RacingPlant
from safefilter.types import ReasonCode

LAG_S, RATE = 0.05, 0.6
DT = 0.02


def plant_wheel(angle: float, command: float, ticks: int = 1) -> float:
    """Drive the simulated car's own steering for whole control ticks."""
    plant = RacingPlant()
    state = np.array([0.0, 0.0, 0.0, 8.0, 0.0, 0.0, angle])
    for _ in range(10 * ticks):
        state = plant.step(state, np.array([0.0, command]))
    return float(state[6])


@pytest.mark.parametrize(
    ("angle", "command"), [(0.0, 0.01), (0.1, 0.45), (0.2, -0.45), (0.1, 0.135), (0.3, 0.3)]
)
def test_actuator_prediction_matches_the_plant(angle: float, command: float) -> None:
    actuator = SteeringActuator(LAG_S, RATE)
    actuator.angle = angle
    assert actuator.predict(command, DT) == pytest.approx(plant_wheel(angle, command), abs=1e-4)
    assert actuator.angle == angle  # predicting does not move the wheels
    actuator.advance(command, DT)
    assert actuator.angle == pytest.approx(plant_wheel(angle, command), abs=1e-4)


@pytest.mark.parametrize("change", [-0.0119, -0.004, 0.0, 0.002, 0.0119])
def test_command_reaches_a_reachable_angle_on_the_plant(change: float) -> None:
    actuator = SteeringActuator(LAG_S, RATE)
    actuator.angle = 0.1
    command = actuator.command_for(0.1 + change, DT)
    assert plant_wheel(0.1, command) == pytest.approx(0.1 + change, abs=1e-4)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_unreachable_angle_turns_the_wheels_at_the_rate_limit(sign: float) -> None:
    actuator = SteeringActuator(LAG_S, RATE)
    command = actuator.command_for(sign * 0.3, DT)
    assert plant_wheel(0.0, command) == pytest.approx(sign * RATE * DT, abs=1e-6)


@pytest.mark.parametrize(
    "options",
    [
        {"steer_lag_s": 0.05},
        {"steer_rate_max": 0.6},
        {"steer_lag_s": 0.0, "steer_rate_max": 0.6},
        {"steer_lag_s": 0.05, "steer_rate_max": -1.0},
        {"steer_lag_s": float("nan"), "steer_rate_max": 0.6},
        {"steer_lag_s": 0.05, "steer_rate_max": float("inf")},
    ],
)
def test_config_needs_two_positive_steering_values(options: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="steer_lag_s and steer_rate_max must"):
        FilterConfig(**options)  # type: ignore[arg-type]


@pytest.mark.parametrize("rate", [-0.1, float("nan"), float("inf")])
def test_margin_rate_must_be_finite_and_nonnegative(rate: float) -> None:
    with pytest.raises(ValueError, match="lateral_margin_rate must"):
        FilterConfig(steer_lag_s=LAG_S, steer_rate_max=RATE, lateral_margin_rate=rate)


def test_margin_rate_needs_the_steering_lag_model() -> None:
    with pytest.raises(ValueError, match="lateral_margin_rate needs"):
        FilterConfig(lateral_margin_rate=0.1)


@pytest.mark.parametrize("margin", [-0.1, float("nan"), float("inf")])
def test_fixed_margin_must_be_finite_and_nonnegative(margin: float) -> None:
    with pytest.raises(ValueError, match="lateral_margin_m must"):
        FilterConfig(steer_lag_s=LAG_S, steer_rate_max=RATE, lateral_margin_m=margin)


def test_fixed_margin_needs_the_steering_lag_model() -> None:
    with pytest.raises(ValueError, match="lateral_margin_m needs"):
        FilterConfig(lateral_margin_m=0.1)


@pytest.mark.parametrize("limit", [0.0, -0.1, float("nan"), float("inf")])
def test_rear_slip_limit_must_be_finite_and_positive(limit: float) -> None:
    with pytest.raises(ValueError, match="rear_slip_max must"):
        FilterConfig(steer_lag_s=LAG_S, steer_rate_max=RATE, rear_slip_max=limit)


def test_rear_slip_limit_needs_the_steering_lag_model() -> None:
    with pytest.raises(ValueError, match="rear_slip_max needs"):
        FilterConfig(rear_slip_max=0.1)


def test_rear_slip_is_limited_by_default_only_with_the_lag_model() -> None:
    lag = {"steer_lag_s": LAG_S, "steer_rate_max": RATE}
    assert FilterConfig().rear_slip_limit is None
    assert FilterConfig(**lag).rear_slip_limit == 0.1
    assert FilterConfig(**lag, rear_slip_max=0.2).rear_slip_limit == 0.2


class WheelBackend:
    """Return a chosen plan, recording what the filter asked for."""

    margin_count = 2
    _half_width = 0.9
    solve_time_s = 0.001
    steer_limits = (-0.45, 0.45)

    def __init__(self, horizon: int) -> None:
        self.wheel_angle = 0.0
        self.states = np.zeros((horizon + 1, 6))
        self.inputs = np.zeros((horizon, 2))
        self.first: float | None = None
        self.status = 0

    def solve(self, x0, u_plan, margins, params):  # type: ignore[no-untyped-def]
        self.seen_angle, self.seen_plan = self.wheel_angle, u_plan.copy()
        self.seen_margins = margins.copy()
        self.states[0] = x0
        self.inputs[0] = u_plan
        if self.first is not None:
            self.inputs[0, 1] = self.first
        return self.status, self.states, self.inputs


def lag_filter(
    margin_rate: float = 0.0, margin_m: float | None = 0.0
) -> tuple[SafetyFilter, WheelBackend]:
    config = FilterConfig(
        horizon=3,
        n_fine=2,
        dt_coarse=0.08,
        max_estimate_age_s=1,
        steer_lag_s=LAG_S,
        steer_rate_max=RATE,
        lateral_margin_rate=margin_rate,
        lateral_margin_m=margin_m,
    )
    backend = WheelBackend(3)
    return SafetyFilter(LinearCar(), backend, lambda x: np.zeros(2), (), config), backend


def step(sf: SafetyFilter, steer: float):  # type: ignore[no-untyped-def]
    return sf.filter(np.zeros(6), np.array([100.0, steer]), monotonic())


def test_safe_driver_command_passes_through_unchanged() -> None:
    sf, backend = lag_filter()
    result = step(sf, 0.4)
    assert backend.seen_plan[1] == pytest.approx(plant_wheel(0.0, 0.4), abs=1e-4)
    np.testing.assert_array_equal(result.u_safe, [100.0, 0.4])
    assert not result.intervened


def test_wheel_angle_follows_the_issued_commands() -> None:
    sf, backend = lag_filter()
    for _ in range(4):
        step(sf, 0.4)
    assert backend.seen_angle == pytest.approx(plant_wheel(0.0, 0.4, ticks=3), abs=1e-4)


def test_changed_plan_is_issued_as_the_command_that_reaches_it() -> None:
    sf, backend = lag_filter()
    backend.first = -0.005
    result = step(sf, 0.4)
    assert plant_wheel(0.0, result.u_safe[1]) == pytest.approx(-0.005, abs=1e-4)
    assert result.intervened
    assert result.intervention_norm == pytest.approx(0.4 - result.u_safe[1])


def test_stored_plan_is_also_converted_to_commands() -> None:
    sf, backend = lag_filter()
    backend.inputs[1, 1] = 0.006
    step(sf, 0.0)
    backend.status = 2
    result = step(sf, 0.4)
    assert result.mode is FilterMode.BACKUP_TAIL
    assert plant_wheel(0.0, result.u_safe[1]) == pytest.approx(0.006, abs=1e-4)


def test_stored_plan_is_replayed_at_its_own_speed() -> None:
    """The last stage lasts 0.08 s, so it covers four control steps and turns the wheels evenly."""
    sf, backend = lag_filter()
    backend.inputs[1:] = [[20.0, 0.004], [30.0, 0.012]]
    step(sf, 0.0)
    backend.status = 2
    angle, forces, angles = 0.0, [], []
    for _ in range(5):
        result = step(sf, 0.4)
        assert result.mode is FilterMode.BACKUP_TAIL
        angle = plant_wheel(angle, result.u_safe[1])
        forces.append(result.u_safe[0])
        angles.append(angle)
    assert forces == [20.0, 30.0, 30.0, 30.0, 30.0]
    assert angles == pytest.approx([0.004, 0.006, 0.008, 0.010, 0.012], abs=2e-4)
    assert step(sf, 0.4).reason is ReasonCode.PLAN_EXHAUSTED


def test_plan_replay_without_the_lag_model_is_unchanged() -> None:
    """Published runs without the lag model play one stage per control step (D49)."""
    config = FilterConfig(horizon=3, n_fine=2, dt_coarse=0.08, max_estimate_age_s=1)
    backend = WheelBackend(3)
    sf = SafetyFilter(LinearCar(), backend, lambda x: np.zeros(2), (), config)
    backend.inputs[1:] = [[20.0, 0.004], [30.0, 0.012]]
    step(sf, 0.0)
    backend.status = 2
    np.testing.assert_array_equal(step(sf, 0.4).u_safe, [20.0, 0.004])
    np.testing.assert_array_equal(step(sf, 0.4).u_safe, [30.0, 0.012])
    assert step(sf, 0.4).mode is FilterMode.TERMINAL


@pytest.mark.parametrize(
    ("vy", "mode"),
    [(0.7, FilterMode.BACKUP_TAIL), (0.9, FilterMode.TERMINAL), (-0.9, FilterMode.TERMINAL)],
)
def test_sliding_car_gets_feedback_instead_of_a_stored_plan(vy: float, mode: FilterMode) -> None:
    """Replaying a plan made before the slide let it grow into a spin (D49)."""
    sf, backend = lag_filter()
    step(sf, 0.0)
    backend.status = 4
    x = np.array([0.0, 0.0, 0.0, 7.5, vy, 0.0])  # rear slip vy / 8 against the limit of 0.1
    assert sf.filter(x, np.zeros(2), monotonic()).mode is mode


def test_sliding_car_gets_feedback_even_when_a_plan_is_found() -> None:
    """Plans may slip as much as the car does, so each one could pass on more throttle (D49)."""
    sf, _ = lag_filter()
    slides, grips = (np.array([0.0, 0.0, 0.0, 7.5, vy, 0.0]) for vy in (0.9, 0.7))
    driver = np.array([3000.0, 0.0])
    result = sf.filter(slides, driver, monotonic())
    assert (result.mode, result.solver_status) == (FilterMode.TERMINAL, 0)
    np.testing.assert_array_equal(result.u_safe, np.zeros(2))
    modes = [sf.filter(grips, driver, monotonic()).mode for _ in range(3)]
    assert modes == [FilterMode.TERMINAL, FilterMode.TERMINAL, FilterMode.NOMINAL]


def test_issued_commands_stay_inside_the_steering_limits() -> None:
    sf, backend = lag_filter()
    backend.first = 0.45
    for _ in range(60):
        result = step(sf, -0.45)
        assert abs(result.u_safe[1]) <= 0.45
    assert backend.seen_angle == pytest.approx(0.45, abs=0.005)


def test_out_of_range_driver_command_is_clipped() -> None:
    sf, _ = lag_filter()
    result = step(sf, 0.8)
    assert result.u_safe[1] == 0.45
    assert result.intervened


def test_terminal_commands_are_not_converted_but_move_the_wheels() -> None:
    config = FilterConfig(
        horizon=3, n_fine=3, max_estimate_age_s=1, steer_lag_s=LAG_S, steer_rate_max=RATE
    )
    backend = WheelBackend(3)
    sf = SafetyFilter(LinearCar(), backend, lambda x: np.array([-5.0, 0.2]), (), config)
    backend.status = 2
    result = step(sf, 0.0)
    assert result.mode is FilterMode.TERMINAL
    np.testing.assert_array_equal(result.u_safe, [-5.0, 0.2])
    step(sf, 0.0)
    assert backend.seen_angle == pytest.approx(plant_wheel(0.0, 0.2), abs=1e-4)


def test_nonfinite_driver_command_still_stops() -> None:
    sf, _ = lag_filter()
    result = step(sf, float("nan"))
    assert result.mode is FilterMode.STOP
    assert np.isfinite(result.u_safe).all()
    assert step(sf, 0.0).solver_status == 0


def test_reset_centres_the_wheels() -> None:
    sf, backend = lag_filter()
    step(sf, 0.4)
    sf.reset(np.zeros(6))
    step(sf, 0.4)
    assert backend.seen_angle == 0.0


def test_solver_without_a_wheel_model_is_rejected() -> None:
    class Plain:
        margin_count = 2

    config = FilterConfig(horizon=3, n_fine=3, steer_lag_s=LAG_S, steer_rate_max=RATE)
    with pytest.raises(ValueError, match="solver does not model steering lag"):
        SafetyFilter(LinearCar(), Plain(), lambda x: np.zeros(2), (), config)  # type: ignore[arg-type]


def step_on_road(sf: SafetyFilter, half_width: float, margin: float):  # type: ignore[no-untyped-def]
    context: dict[str, object] = {
        "params": np.tile([0.0, half_width, half_width], (4, 1)),
        "margins": np.full((4, 2), margin),
    }
    return sf.filter(np.zeros(6), np.zeros(2), monotonic(), context=context)


def test_margin_grows_with_look_ahead_time_on_both_sides() -> None:
    sf, backend = lag_filter(margin_rate=0.5)
    result = step_on_road(sf, half_width=4.0, margin=0.1)
    expected = 0.1 + 0.5 * np.array([0.0, 0.02, 0.04, 0.12])
    np.testing.assert_allclose(backend.seen_margins, np.column_stack([expected, expected]))
    np.testing.assert_array_equal(result.margins, backend.seen_margins)


def test_growing_margin_leaves_room_on_a_narrow_road() -> None:
    sf, backend = lag_filter(margin_rate=100.0)
    step_on_road(sf, half_width=2.0, margin=0.1)
    np.testing.assert_allclose(backend.seen_margins[0], 0.1)
    np.testing.assert_allclose(backend.seen_margins[1:], 0.85 * (2.0 - 0.9))


def test_growing_margin_never_reduces_a_larger_margin() -> None:
    sf, backend = lag_filter(margin_rate=0.5)
    step_on_road(sf, half_width=1.0, margin=0.3)
    np.testing.assert_allclose(backend.seen_margins, 0.3)


def test_cars_keep_off_the_edge_by_default_with_the_lag_model() -> None:
    """The solver settles often enough with this model to hold a car right at the edge (D49)."""
    sf, backend = lag_filter(margin_rate=0.5, margin_m=None)
    step_on_road(sf, half_width=4.0, margin=0.1)
    expected = 0.1 + 0.6 + 0.5 * np.array([0.0, 0.02, 0.04, 0.12])
    np.testing.assert_allclose(backend.seen_margins, np.column_stack([expected, expected]))


def test_fixed_margin_leaves_room_on_a_narrow_road() -> None:
    sf, backend = lag_filter(margin_m=5.0)
    step_on_road(sf, half_width=2.0, margin=0.1)
    np.testing.assert_allclose(backend.seen_margins, 0.85 * (2.0 - 0.9))


def test_margins_are_untouched_when_both_are_zero() -> None:
    sf, backend = lag_filter()
    step_on_road(sf, half_width=4.0, margin=0.1)
    np.testing.assert_array_equal(backend.seen_margins, np.full((4, 2), 0.1))
