import tracemalloc
from statistics import NormalDist
from time import monotonic

import numpy as np
import pytest
from tests.unit.test_ensemble_tube import LinearCar, Predictions, build_tube

from safefilter import FilterConfig, FilterMode, ReasonCode, SafetyFilter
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


@pytest.mark.parametrize("steps", [0, 1.5, float("nan")])
def test_low_certainty_window_requires_a_positive_step_count(steps):
    with pytest.raises(ValueError, match="low_certainty_steps must"):
        FilterConfig(low_certainty_steps=steps)
