from time import monotonic

import numpy as np
import pytest

from safefilter import SafetyFilter
from safefilter.backup.diffdrive_brake import DiffDriveBrake
from safefilter.config import FilterConfig
from safefilter.constraints import ObstacleDiscs
from safefilter.models import DiffDrive, DiffDriveParams
from safefilter.solvers import CasadiDiffDriveBackend
from safefilter.tightening import ConstantSchedule
from safefilter.types import FilterMode, ReasonCode


@pytest.fixture(scope="module")
def model():
    return DiffDrive(DiffDriveParams(tau_v_s=0.20, tau_omega_s=0.35))


@pytest.fixture(scope="module")
def backend(model):
    return CasadiDiffDriveBackend(model, ObstacleDiscs(count=2))


@pytest.fixture
def discs():
    return np.tile([5.0, 0.0, 0.1, -3.0, 1.0, 0.2], (21, 1))


def test_safe_proposal_passes_through_filter_with_stopped_continuation(model, backend, discs):
    config = FilterConfig(horizon=20, n_fine=20, dt_fine=0.05, deadline_s=10)
    psf = SafetyFilter(model, backend, DiffDriveBrake(model), config=config)
    x = np.array([0.5, 0.1, -0.3, 0.12, -0.2])
    proposal = np.array([0.5, 1.3])
    psf.reset(x)
    result = psf.filter(x, proposal, monotonic(), context={"params": discs})
    assert result.mode is FilterMode.NOMINAL
    np.testing.assert_allclose(result.u_safe, proposal, atol=1e-6, rtol=0)
    np.testing.assert_allclose(result.predicted_states[1], model.step(x, proposal), atol=1e-8)
    np.testing.assert_allclose(result.predicted_states[-1, 3:], 0, atol=1e-7)
    assert backend.max_slack <= 1e-8


def test_one_active_disc_has_known_projection(model, backend, discs):
    # Only the second disc at stage 1 is close. RK4 straight-line displacement
    # from rest is linear in v_cmd. Place the tightened face at v_cmd = 0.10.
    x = np.zeros(5)
    dx = model.step(x, np.array([0.1, 0]))[0]
    discs[1, 3:] = [0.22 + 0.08 + 0.01 + dx, 0.0, 0.08]
    margins = np.zeros((21, 2))
    margins[1, 1] = 0.01
    backend.reset_warm_start()
    status, states, inputs = backend.solve(x, np.array([0.5, 0]), margins, discs)
    assert status == 0
    np.testing.assert_allclose(inputs[0], [0.1, 0], atol=1e-6, rtol=0)
    np.testing.assert_allclose(states[-1, 3:], 0, atol=1e-7)
    assert backend.max_slack <= 1e-8
    assert np.all(inputs >= [-0.26, -1.8])
    assert np.all(inputs <= [0.60, 1.8])


def test_unavoidable_path_penetration_is_reported_in_metres(backend, discs):
    discs[0, :3] = [0.30, 0.0, 0.1]
    status, _, _ = backend.solve(np.zeros(5), np.zeros(2), np.zeros((21, 2)), discs)
    assert status == 0
    assert backend.max_slack == pytest.approx(0.02)


def test_terminal_obstacle_cannot_be_relaxed(backend, discs):
    discs[-1, :3] = [0.1, 0.0, 2.0]
    status, states, inputs = backend.solve(np.zeros(5), np.zeros(2), np.zeros((21, 2)), discs)
    assert status != 0
    assert np.isnan(states).all()
    assert np.isnan(inputs).all()


def test_bad_obstacle_data_never_disables_a_constraint(backend, discs):
    margins = np.zeros((21, 2))
    with pytest.raises(ValueError, match="shapes"):
        backend.solve(np.zeros(5), np.zeros(2), margins, discs[:-1])
    discs[4, 5] = -0.1
    with pytest.raises(ValueError, match="nonnegative"):
        backend.solve(np.zeros(5), np.zeros(2), margins, discs)
    discs[4, 5] = np.nan
    assert backend.solve(np.zeros(5), np.zeros(2), margins, discs)[0] == 1


@pytest.mark.parametrize(("v", "omega"), [(0.60, -1.8), (-0.26, 1.8)])
def test_backup_stops_within_horizon_without_reversing(model, v, omega):
    brake = DiffDriveBrake(model)
    x = np.array([0.4, -0.2, 0.1, v, omega])
    for _ in range(20):
        u = brake(x)
        assert np.all(u >= [-0.26, -1.8])
        assert np.all(u <= [0.60, 1.8])
        next_x = model.step(x, u)
        assert np.all(next_x[3:] * x[3:] >= -1e-15)
        assert np.all(np.abs(next_x[3:]) <= np.abs(x[3:]) + 1e-15)
        x = next_x
    np.testing.assert_allclose(x[3:], 0, atol=1e-12)
    np.testing.assert_allclose(brake(x), 0, atol=1e-12)


@pytest.mark.parametrize(
    ("cause", "reason"),
    [
        ("stale", ReasonCode.STALE_ESTIMATE),
        ("nan", ReasonCode.NAN_INPUT),
        ("status_one", ReasonCode.NAN_INPUT),
        ("low_certainty", ReasonCode.LOW_CERTAINTY),
    ],
)
def test_stop_outputs_zero_through_recovery(model, backend, discs, monkeypatch, cause, reason):
    config = FilterConfig(horizon=20, n_fine=20, dt_fine=0.05, deadline_s=1, max_estimate_age_s=0.1)
    modules = (ConstantSchedule(20, backend.margin_count, 0.0),) if cause == "low_certainty" else ()
    psf = SafetyFilter(model, backend, DiffDriveBrake(model), tightening=modules, config=config)
    x = np.array([0.0, 0.0, 0.0, 0.2, 0.1])
    proposal = np.array([0.2, 0.1])
    psf.reset(x)
    initial = psf.filter(x, proposal, monotonic(), context={"params": discs})
    assert initial.mode is FilterMode.NOMINAL
    bad_x = np.full(5, np.nan) if cause == "nan" else x
    with monkeypatch.context() as fault:
        if cause == "status_one":
            fault.setattr(backend, "solve", lambda *args: (1, np.empty((0, 5)), np.empty((0, 2))))
        elif cause == "low_certainty":
            fault.setattr(psf, "_tighten", lambda base, *args: (base, 0.0))
        timestamp = monotonic() - (1.0 if cause == "stale" else 0.0)
        result = psf.filter(bad_x, proposal, timestamp, context={"params": discs})
    assert result.mode is FilterMode.STOP
    assert result.reason is reason
    np.testing.assert_array_equal(result.u_safe, [0.0, 0.0])
    for _ in range(2):
        result = psf.filter(x, proposal, monotonic(), context={"params": discs})
        assert result.mode is FilterMode.STOP
        np.testing.assert_array_equal(result.u_safe, [0.0, 0.0])
    result = psf.filter(x, proposal, monotonic(), context={"params": discs})
    assert result.mode is FilterMode.NOMINAL
    assert result.reason is ReasonCode.RECOVERED
    np.testing.assert_allclose(result.u_safe, proposal, atol=1e-6, rtol=0)


def test_diffdrive_retains_terminal_velocity_feedback(model, backend, discs):
    config = FilterConfig(horizon=20, n_fine=20, dt_fine=0.05, deadline_s=10)
    psf = SafetyFilter(model, backend, DiffDriveBrake(model), config=config)
    x = np.array([0.0, 0.0, 0.0, 0.2, 0.1])
    # Penetration at the fixed initial state exceeds the terminal slack threshold.
    discs[0, :3] = [0.1, 0.0, 0.1]
    psf.reset(x)
    result = psf.filter(x, np.zeros(2), monotonic(), context={"params": discs})
    assert result.mode is FilterMode.TERMINAL
    assert result.reason is ReasonCode.SLACK_TOO_LARGE
    np.testing.assert_allclose(result.u_safe, [-0.26, -0.65119], atol=1e-5, rtol=0)
