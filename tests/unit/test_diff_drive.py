import casadi as ca
import numpy as np
import pytest

from safefilter.models import DiffDrive, DiffDriveParams


@pytest.fixture
def model():
    return DiffDrive(DiffDriveParams(tau_v_s=0.20, tau_omega_s=0.35))


def test_derivative_projects_body_velocity_into_world_frame(model):
    x = np.array([3.0, -2.0, np.pi / 2, -0.2, 0.4])
    u = np.array([0.0, -0.3])
    np.testing.assert_allclose(
        model.derivative(x, u), [0.0, -0.2, 0.4, 1.0, -2.0], atol=1e-12, rtol=0
    )


def test_casadi_derivative_agrees_with_numpy(model, rng):
    x_sym, u_sym, p_sym, xdot = model.casadi_dynamics()
    rhs = ca.Function("diff_drive_rhs", [x_sym, u_sym, p_sym], [xdot])
    for _ in range(100):
        x = rng.uniform([-3, -3, -np.pi, -0.26, -1.8], [3, 3, np.pi, 0.60, 1.8])
        u = rng.uniform([-0.26, -1.8], [0.60, 1.8])
        np.testing.assert_allclose(
            np.asarray(rhs(x, u, [])).ravel(), model.derivative(x, u), atol=1e-12, rtol=0
        )


def test_discrete_jacobians_match_central_differences(model):
    x = np.array([1.5, -0.6, -0.8, 0.4, -0.6])
    u = np.array([-0.2, 1.2])
    dt = 0.05
    eps = 1e-6
    a, b = model.linearize(x, u, dt)
    fd_a = np.column_stack(
        [
            (model.step(x + dx, u, dt) - model.step(x - dx, u, dt)) / (2 * eps)
            for dx in eps * np.eye(5)
        ]
    )
    fd_b = np.column_stack(
        [
            (model.step(x, u + du, dt) - model.step(x, u - du, dt)) / (2 * eps)
            for du in eps * np.eye(2)
        ]
    )
    for actual, expected in ((a, fd_a), (b, fd_b)):
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-6


def test_zero_command_preserves_standstill_at_nonzero_pose(model):
    x = np.array([3.0, -2.0, 0.6, 0.0, 0.0])
    np.testing.assert_array_equal(model.step(x, np.zeros(2), dt=0.05), x)


@pytest.mark.parametrize(("channel", "command", "tau_s"), [(0, 0.5, 0.20), (1, -1.2, 0.35)])
def test_velocity_step_reaches_63_percent_within_one_tick_of_tau(model, channel, command, tau_s):
    x = np.zeros(5)
    u = np.zeros(2)
    u[channel] = command
    dt = 0.05
    for tick in range(1, round(tau_s / dt) + 2):
        x = model.step(x, u)
        if x[3 + channel] / command >= 0.63:
            assert abs(tick * dt - tau_s) <= dt
            break
    else:
        pytest.fail("Velocity did not reach 63% of the command")


@pytest.mark.parametrize(("tau_v_s", "tau_omega_s"), [(0.0, 0.35), (0.20, np.inf)])
def test_params_reject_invalid_time_constants(tau_v_s, tau_omega_s):
    with pytest.raises(ValueError, match="must be finite and positive"):
        DiffDriveParams(tau_v_s=tau_v_s, tau_omega_s=tau_omega_s)
