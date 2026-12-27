import tracemalloc
from statistics import NormalDist
from time import monotonic, sleep

import numpy as np
import pytest
from tests.unit.test_ensemble_tube import LinearCar, Predictions, build_tube

from safefilter import FilterConfig, FilterMode, ReasonCode, SafetyFilter
from safefilter.backup import CentrelineBrake
from safefilter.tightening import ConstantSchedule, CovarianceTube


class Backend:
    margin_count = 2
    solve_time_s = 0.001

    def __init__(self, horizon):
        self.states = np.zeros((horizon + 1, 6))
        self.inputs = np.zeros((horizon, 2))
        self.status = 0

    def solve(self, x0, u_plan, margins, params):
        self.margins = margins
        self.states[0] = x0
        return self.status, self.states, self.inputs


def setup_filter(horizon=3, modules=(), **options):
    cfg = FilterConfig(horizon=horizon, n_fine=horizon, max_estimate_age_s=1, **options)
    backend = Backend(horizon)
    return SafetyFilter(LinearCar(), backend, lambda x: np.zeros(2), modules, cfg), backend


def test_slow_preprocessing_triggers_deadline():
    class SlowTightening(ConstantSchedule):
        delay_s = 0.0

        def margins(self, *args):
            sleep(self.delay_s)
            return super().margins(*args)

    deadline_s = 0.1
    module = SlowTightening(3, 2, 0.0)
    sf, backend = setup_filter(modules=(module,), deadline_s=deadline_s)
    x, u = np.zeros(6), np.ones(2)
    assert sf.filter(x, u, monotonic()).mode is FilterMode.NOMINAL
    module.delay_s = 1.5 * deadline_s

    result = sf.filter(x, u, monotonic())

    assert (result.mode, result.reason) == (FilterMode.BACKUP_TAIL, ReasonCode.DEADLINE_EXCEEDED)
    assert result.solve_time_s == backend.solve_time_s
    assert result.total_time_s >= module.delay_s


def test_solver_is_told_when_the_step_must_end():
    sf, backend = setup_filter(deadline_s=0.5)
    backend.stop_at = None
    before = monotonic()

    sf.filter(np.zeros(6), np.ones(2), before)

    assert before + 0.5 <= backend.stop_at <= monotonic() + 0.5


def test_nonfinite_solver_time_still_triggers_stop():
    sf, backend = setup_filter()
    backend.solve_time_s = np.nan

    result = sf.filter(np.zeros(6), np.zeros(2), monotonic())

    assert (result.mode, result.reason) == (FilterMode.STOP, ReasonCode.NAN_INPUT)


def test_shift_uses_trusted_plan_not_backend_workspace_or_current_proposal():
    predictions = Predictions(4)
    sf, backend = setup_filter(modules=(build_tube(predictions, 3),))
    backend.states[1:, 3] = [3, 5, 7]
    backend.inputs[:, 0] = [11, 12, 13]
    x, u = np.zeros(6), np.zeros(2)
    first = sf.filter(x, u, monotonic())
    assert first.mode is FilterMode.NOMINAL
    backend.states.fill(0)
    backend.inputs.fill(0)
    backend.status = 2
    second = sf.filter(x, u, monotonic())
    np.testing.assert_array_equal(predictions.features[:, 0], [3, 5, 7, 7])
    np.testing.assert_array_equal(predictions.features[:, 3], [12, 13, 13, 13])
    assert second.mode is FilterMode.BACKUP_TAIL
    assert second.margins is first.margins is backend.margins
    sf.filter(x, u, monotonic())
    np.testing.assert_array_equal(predictions.features[:, 0], [5, 7, 7, 7])
    sf.reset(x)
    sf.filter(x, u, monotonic())
    assert not predictions.features.any()


@pytest.mark.parametrize(("tube_on", "gate_on"), [(False, True), (True, False), (True, True)])
def test_independent_tube_and_consecutive_certainty_gate(tube_on, gate_on):
    predictions = Predictions(4)
    sf, backend = setup_filter(
        modules=(build_tube(predictions, 3),),
        use_ensemble_tightening=tube_on,
        use_certainty_constraint=gate_on,
        certainty_min=0.8,
        low_certainty_steps=2,
    )
    x, u = np.zeros(6), np.ones(2)
    for spread, stop in [(10, False), (0, False), (10, False), (10, gate_on)]:
        predictions.means[0, -1, 0] = spread
        result = sf.filter(x, u, monotonic())
        assert result.min_certainty == pytest.approx((2 + 1 / (1 + spread**2 * 3 / 16)) / 3)
        assert result.mode is (FilterMode.STOP if stop else FilterMode.NOMINAL)
        assert result.reason is (ReasonCode.LOW_CERTAINTY if stop else ReasonCode.OK)
        assert bool(backend.margins.any()) == tube_on


@pytest.mark.parametrize(("method", "expected"), [("quadrature", 5), ("minkowski", 7)])
def test_source_switches_combination_and_lateral_cap(method, expected):
    class Latency(ConstantSchedule):
        name = "latency"

    class Estimation(ConstantSchedule):
        name = "estimation"

    sf, backend = setup_filter(
        modules=(Latency(3, 2, 3), Estimation(3, 2, 9)),
        use_estimation_tightening=False,
        combination_mode=method,
    )
    supplied = np.full((4, 2), 4.0)
    context = {"margins": supplied, "params": np.tile([0.0, 2.0, 20.0], (4, 1))}
    result = sf.filter(np.zeros(6), np.zeros(2), monotonic(), context=context)
    np.testing.assert_allclose(result.margins, np.tile([1.7, expected], (4, 1)))
    np.testing.assert_array_equal(supplied, 4.0)
    assert backend.margins is result.margins


def test_disabled_sources_match_nominal_exactly(monkeypatch):
    monkeypatch.setattr("safefilter.filter.monotonic", lambda: 1.0)
    sf, _ = setup_filter(
        modules=(build_tube(Predictions(4), 3), ConstantSchedule(3, 2, 2, enabled=False)),
        use_ensemble_tightening=False,
        use_certainty_constraint=False,
    )
    nominal, _ = setup_filter()
    x, u = np.arange(6.0), np.arange(2.0)
    actual, expected = sf.filter(x, u, 1.0), nominal.filter(x, u, 1.0)
    for key in vars(expected):
        np.testing.assert_equal(getattr(actual, key), getattr(expected, key))


@pytest.mark.parametrize("with_latency", [True, False])
def test_estimate_seeds_only_the_estimator_track(with_latency):
    class Latency(CovarianceTube):
        name = "latency"

    a = np.tile(np.eye(6), (3, 1, 1))
    b, k = np.zeros((3, 6, 2)), np.zeros((3, 2, 6))
    q = np.zeros_like(a)
    q[:, 1, 1] = 1
    sources = (CovarianceTube(a, b, k, 2), Latency(a, b, k, 2, Q=q))
    sf, _ = setup_filter(modules=sources, use_latency_tightening=with_latency)
    result = sf.filter(np.zeros(6), np.zeros(2), monotonic(), P_est=4 * np.eye(6))
    expected = NormalDist().inv_cdf(0.95) * np.sqrt(4 + with_latency * np.arange(4))
    np.testing.assert_allclose(result.margins, np.column_stack((expected, expected)))


def test_filter_does_not_allocate_a_horizon_vector_per_step():
    horizon = 2048
    predictions = Predictions(horizon + 1)
    predictions.means[1, :, 0] = 2.0
    sf, _ = setup_filter(horizon, (build_tube(predictions, horizon),))
    x, u = np.zeros(6), np.zeros(2)
    sf.filter(x, u, monotonic())
    tracemalloc.start()
    try:
        sf.filter(x, u, monotonic())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < (horizon + 1) * np.dtype(np.float64).itemsize


def test_nonfinite_corridor_stops_before_solving():
    sf, backend = setup_filter(modules=(build_tube(Predictions(4), 3),))
    params = np.tile([0.0, 3.0, 3.0], (4, 1))
    params[-1, 1] = np.nan
    result = sf.filter(np.zeros(6), np.zeros(2), monotonic(), context={"params": params})
    assert (result.mode, result.reason) == (FilterMode.STOP, ReasonCode.NAN_INPUT)
    assert not hasattr(backend, "margins")


@pytest.mark.parametrize("cause", ["stale", "nan", "status_one", "low_certainty"])
def test_racing_stop_uses_straight_braking(cause):
    predictions = Predictions(4)
    predictions.means[0, -1, 0] = 100
    sf, backend = setup_filter(
        modules=(build_tube(predictions, 3),) if cause == "low_certainty" else (),
        certainty_min=0.8,
    )
    sf.backup = CentrelineBrake(lambda _: 0.0, 2500.0, 0.45)
    x = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    sf.reset(x)
    backend.status = 1 if cause == "status_one" else 0
    measured = np.full(6, np.nan) if cause == "nan" else x
    t_meas = monotonic() - 2 if cause == "stale" else monotonic()
    result = sf.filter(measured, np.zeros(2), t_meas)
    assert result.mode is FilterMode.STOP
    np.testing.assert_array_equal(result.u_safe, [-2500.0, 0.0])


def test_racing_terminal_keeps_centreline_steering():
    sf, backend = setup_filter()
    sf.backup = CentrelineBrake(lambda _: 0.0, 2500.0, 0.45)
    x = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    sf.reset(x)
    backend.status = 2
    result = sf.filter(x, np.zeros(2), monotonic())
    assert result.mode is FilterMode.TERMINAL
    np.testing.assert_allclose(result.u_safe, [-2500.0, -0.45])


def test_stale_racing_estimate_does_not_replace_last_trusted_velocity():
    sf, _ = setup_filter()
    sf.backup = CentrelineBrake(lambda _: 0.0, 2500.0, 0.45)
    trusted = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    sf.reset(trusted)
    stale = trusted.copy()
    stale[3] = -1.0
    result = sf.filter(stale, np.zeros(2), monotonic() - 2)
    assert result.mode is FilterMode.STOP
    np.testing.assert_array_equal(result.u_safe, [-2500.0, 0.0])


def test_racing_stop_does_not_hold_signed_brake_force_across_an_estimate_outage():
    sf, _ = setup_filter()
    sf.backup = CentrelineBrake(lambda _: 0.0, 2500.0, 0.45)
    trusted = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    sf.reset(trusted)
    t_stale = monotonic() - 2
    result = sf.filter(trusted, np.zeros(2), t_stale)
    np.testing.assert_array_equal(result.u_safe, [-2500.0, 0.0])
    for _ in range(3):
        result = sf.filter(trusted, np.zeros(2), t_stale)
        assert result.mode is FilterMode.STOP
        np.testing.assert_array_equal(result.u_safe, [0.0, 0.0])
    result = sf.filter(trusted, np.zeros(2), monotonic())
    assert result.mode is FilterMode.STOP
    np.testing.assert_array_equal(result.u_safe, [-2500.0, 0.0])


@pytest.mark.parametrize("cause", ["stale", "nan"])
def test_racing_stop_before_first_trusted_estimate_does_not_guess_velocity(cause):
    sf, _ = setup_filter()
    sf.backup = CentrelineBrake(lambda _: 0.0, 2500.0, 0.45)
    x = np.array([0.0, 1.0, 0.0, 4.0, 0.0, 0.0])
    if cause == "nan":
        x[0] = np.nan
    result = sf.filter(x, np.zeros(2), monotonic() - (2 if cause == "stale" else 0))
    assert result.mode is FilterMode.STOP
    np.testing.assert_array_equal(result.u_safe, [0.0, 0.0])


def test_racing_brakes_from_fresh_estimate_even_if_proposal_is_nonfinite():
    sf, _ = setup_filter()
    sf.backup = CentrelineBrake(lambda _: 0.0, 2500.0, 0.45)
    x = np.array([0.0, 1.0, 0.0, 4.0, 0.0, 0.0])
    result = sf.filter(x, np.array([np.nan, 0.0]), monotonic())
    assert result.mode is FilterMode.STOP
    np.testing.assert_array_equal(result.u_safe, [-2500.0, 0.0])


IN_A_BEND = np.array([0.0, 1.0, 0.0, 4.0, 0.0, 0.0])


def stopped_filter(**options):
    predictions = Predictions(4)
    sf, backend = setup_filter(
        modules=(build_tube(predictions, 3),), certainty_min=0.8, steer_in_stop=True, **options
    )
    sf.backup = CentrelineBrake(lambda _: 0.06, 2500.0, 0.45)
    sf.reset(IN_A_BEND)
    return sf, backend, predictions


def test_low_certainty_stop_steers_through_the_bend_until_recovery():
    sf, _, predictions = stopped_filter()
    follow = sf.backup(IN_A_BEND)
    assert follow[1] != 0.0
    predictions.means[0, -1, 0] = 100
    result = sf.filter(IN_A_BEND, np.zeros(2), monotonic())
    assert (result.mode, result.reason) == (FilterMode.STOP, ReasonCode.LOW_CERTAINTY)
    np.testing.assert_array_equal(result.u_safe, follow)
    predictions.means[0, -1, 0] = 0
    for _ in range(2):  # good solves that do not yet end STOP
        result = sf.filter(IN_A_BEND, np.zeros(2), monotonic())
        assert result.mode is FilterMode.STOP
        np.testing.assert_array_equal(result.u_safe, follow)
    assert sf.filter(IN_A_BEND, np.zeros(2), monotonic()).mode is FilterMode.NOMINAL


@pytest.mark.parametrize("cause", ["stale", "nan"])
def test_stop_never_steers_on_a_lost_estimate(cause):
    sf, _, _ = stopped_filter()
    lost = np.full(6, np.nan) if cause == "nan" else IN_A_BEND
    age = 2 if cause == "stale" else 0
    result = sf.filter(lost, np.zeros(2), monotonic() - age)
    assert result.mode is FilterMode.STOP
    np.testing.assert_array_equal(result.u_safe, [-2500.0, 0.0])
    result = sf.filter(lost, np.zeros(2), monotonic() - age)
    np.testing.assert_array_equal(result.u_safe, [0.0, 0.0])
    # A fresh estimate returns while STOP still holds: steer again.
    result = sf.filter(IN_A_BEND, np.zeros(2), monotonic())
    assert result.mode is FilterMode.STOP
    np.testing.assert_array_equal(result.u_safe, sf.backup(IN_A_BEND))


@pytest.mark.parametrize("steps", [0, 1.5, float("nan")])
def test_low_certainty_window_requires_a_positive_step_count(steps):
    with pytest.raises(ValueError, match="low_certainty_steps must"):
        FilterConfig(low_certainty_steps=steps)
