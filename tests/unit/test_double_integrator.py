import casadi as ca
import numpy as np

from safefilter.models import DoubleIntegrator
from safefilter.types import DynamicsModel


def test_rk4_matches_piecewise_constant_trajectory() -> None:
    model: DynamicsModel = DoubleIntegrator()
    x = np.array([0.3, -0.8])
    p, v = x
    for dt, a in [(0.07, 1.5), (0.13, -2.0), (0.31, 0.0), (0.49, 0.9)]:
        x = model.step(x, np.array([a]), dt)
        p, v = p + v * dt + 0.5 * a * dt**2, v + a * dt
        np.testing.assert_allclose(x, [p, v], rtol=0, atol=1e-10)


def test_casadi_dynamics_agree_with_numpy_step_at_seeded_states(
    rng: np.random.Generator,
) -> None:
    model = DoubleIntegrator()
    x_sym, u_sym, p_sym, xdot = model.casadi_dynamics()
    dynamics = ca.Function("double_integrator_rhs", [x_sym, u_sym, p_sym], [xdot])
    dt = 0.25
    for sample in rng.standard_normal((100, 3)):
        x, u = sample[:2], sample[2:]
        # With constant acceleration, the midpoint derivative is the mean over the step.
        midpoint = model.step(x, u, dt / 2)
        symbolic = np.asarray(dynamics(midpoint, u, np.empty(0))).ravel()
        np.testing.assert_allclose(symbolic, (model.step(x, u, dt) - x) / dt, rtol=0, atol=1e-10)


def test_linearization_predicts_discrete_state_and_input_perturbations() -> None:
    model = DoubleIntegrator()
    assert isinstance(model, DynamicsModel)
    x, u = np.array([0.3, -0.8]), np.array([1.5])
    dt = 0.23
    a, b = model.linearize(x, u, dt)
    nominal = model.step(x, u, dt)
    for i, dx in enumerate(np.eye(2)):
        np.testing.assert_allclose(model.step(x + dx, u, dt) - nominal, a[:, i], atol=1e-10)
    np.testing.assert_allclose(model.step(x, u + 1, dt) - nominal, b[:, 0], atol=1e-10)
