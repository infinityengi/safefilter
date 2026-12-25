import casadi as ca
import numpy as np
import pytest

from safefilter.models import DynamicBicycle, FrenetBicycle, Track


def test_symbolic_rhs_and_rk4_jacobians(rng):
    model = FrenetBicycle()
    x_sym, u_sym, p_sym, xdot = model.casadi_dynamics()
    rhs = ca.Function("frenet_rhs", [x_sym, u_sym, p_sym], [xdot])
    dt = 0.02
    eps = 1e-6
    for _ in range(100):
        x = rng.uniform([0, -1, -0.3, 0, -0.3, -0.5], [30, 1, 0.3, 15, 0.3, 0.5])
        u = rng.uniform([-3000, -0.35], [2000, 0.35])
        kappa = rng.uniform(-0.2, 0.2)
        np.testing.assert_allclose(
            model.derivative(x, u, kappa), np.asarray(rhs(x, u, kappa)).ravel(), atol=1e-9, rtol=0
        )
        a, b = model.linearize(x, u, dt, kappa)
        fd_a = np.column_stack(
            [
                (model.step(x + dx, u, dt, kappa) - model.step(x - dx, u, dt, kappa)) / (2 * eps)
                for dx in eps * np.eye(6)
            ]
        )
        fd_b = np.column_stack(
            [
                (model.step(x, u + du, dt, kappa) - model.step(x, u - du, dt, kappa)) / (2 * eps)
                for du in eps * np.eye(2)
            ]
        )
        for actual, expected in ((a, fd_a), (b, fd_b)):
            assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-5


def test_rollout_matches_cartesian_bicycle_on_constant_curvature_arc():
    radius = 20.0
    theta = np.linspace(0.0, 2 * np.pi, 256, endpoint=False)
    track = Track(
        np.column_stack((radius * np.cos(theta), radius * np.sin(theta), np.ones((256, 2))))
    )
    x = np.array([5.0, 0.4, -0.01, 6.0, 0.0, 0.0])
    cartesian = np.array([*track.frenet_to_cartesian(*x[:3]), *x[3:]])
    u = np.array([-350.0, 0.16])
    model = FrenetBicycle(1 / radius)
    reference = DynamicBicycle()
    for _ in range(50):
        x = model.step(x, u, 0.02)
        cartesian = reference.step(cartesian, u, 0.02)
        projected = track.cartesian_to_frenet(*cartesian[:3])
        assert np.linalg.norm(x[:2] - projected[:2]) < 0.01
        assert abs(x[2] - projected[2]) < 1e-3
        np.testing.assert_allclose(x[3:], cartesian[3:], atol=1e-12, rtol=0)


def test_frenet_chart_rejects_singular_offset():
    model = FrenetBicycle(0.25)
    x = np.array([0.0, 4.0, 0.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="1 - n"):
        model.step(x, np.zeros(2), 0.02)


def test_friction_setting_reaches_the_numeric_and_symbolic_dynamics():
    x, u = np.array([0.0, 0.2, 0.1, 8.0, -0.4, 1.1]), np.array([-2500.0, 0.15])
    model = FrenetBicycle(0.08, friction=0.65)
    x_sym, u_sym, p_sym, xdot = model.casadi_dynamics()
    symbolic = np.ravel(ca.Function("rhs", [x_sym, u_sym, p_sym], [xdot])(x, u, 0.08))
    np.testing.assert_allclose(model.derivative(x, u), symbolic, atol=1e-9)
    np.testing.assert_allclose(symbolic[3:], DynamicBicycle(friction=0.65).derivative(x, u)[3:])
