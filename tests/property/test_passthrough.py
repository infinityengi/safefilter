from time import monotonic

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from safefilter import FilterConfig, FilterMode, ReasonCode, SafetyFilter
from safefilter.constraints import BoxConstraints, StandstillTerminalSet
from safefilter.models import DoubleIntegrator
from safefilter.solvers import CasadiSolverBackend


@pytest.fixture(scope="module")
def psf() -> SafetyFilter:
    config = FilterConfig(horizon=4, n_fine=4, dt_fine=0.25, deadline_s=2.0)
    box = BoxConstraints(
        np.array([-1.0, -2.0]), np.array([1.0, 2.0]), np.array([-1.0]), np.array([1.0])
    )
    model = DoubleIntegrator()
    solver = CasadiSolverBackend(model, box, StandstillTerminalSet(box), config)
    return SafetyFilter(model, solver, lambda x: np.clip(-x[1:] / 0.25, -1.0, 1.0), config=config)


@settings(max_examples=20, deadline=None)
@given(p=st.floats(-0.25, 0.25), v=st.floats(-0.1, 0.1), a=st.floats(-0.4, 0.4))
def test_safe_first_input_is_idempotent(psf: SafetyFilter, p: float, v: float, a: float) -> None:
    # Even at the extremes, three remaining stages can brake uniformly to standstill.
    x, proposal = np.array([p, v]), np.array([a])
    psf.reset(x)
    result = psf.filter(x, proposal, monotonic())
    again = psf.filter(x, result.u_safe, monotonic())
    for r in (result, again):
        assert r.mode is FilterMode.NOMINAL
        assert r.reason is ReasonCode.OK
        assert r.solver_status == 0
        assert not r.intervened
        assert abs(r.u_safe[0] - a) <= 1e-6
        assert 0.0 < r.solve_time_s <= r.total_time_s
        assert r.min_certainty == 1.0
        assert r.margins.shape == (5, 6)
        assert not r.margins.any()
        np.testing.assert_allclose(r.predicted_states[0], x, rtol=0, atol=1e-8)
        assert abs(r.predicted_states[-1, 1]) < 1e-8


def test_failure_uses_remaining_controls_then_terminal(psf: SafetyFilter) -> None:
    x = np.zeros(2)
    u = np.array([0.5])
    psf.reset(x)
    nominal = psf.filter(x, u, monotonic())
    tail = np.diff(nominal.predicted_states[1:, 1]) / 0.25
    outside = np.array([1.01, 0.0])
    for expected in tail:
        r = psf.filter(outside, u, monotonic())
        assert (r.mode, r.reason) == (FilterMode.BACKUP_TAIL, ReasonCode.SOLVER_FAILED)
        assert r.u_safe[0] == pytest.approx(expected, abs=1e-8)
    r = psf.filter(outside, u, monotonic())
    assert (r.mode, r.reason) == (FilterMode.TERMINAL, ReasonCode.PLAN_EXHAUSTED)
    assert r.u_safe[0] == 0.0

    psf.reset(x)
    r = psf.filter(x, u, monotonic())
    assert r.mode is FilterMode.NOMINAL
    psf.reset(x)
    assert psf.filter(outside, u, monotonic()).mode is FilterMode.TERMINAL


def test_unusable_measurement_stops_without_solving(psf: SafetyFilter) -> None:
    x, u = np.array([0.0, 0.125]), np.zeros(1)
    psf.reset(x)
    stale = psf.filter(x, u, monotonic() - 10.0)
    invalid = psf.filter(np.full(2, np.nan), u, monotonic())
    for result, reason in ((stale, ReasonCode.STALE_ESTIMATE), (invalid, ReasonCode.NAN_INPUT)):
        assert (result.mode, result.reason) == (FilterMode.STOP, reason)
        assert result.solver_status == -1
        assert result.solve_time_s == 0.0
        assert result.u_safe[0] == -0.5
