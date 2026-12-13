import casadi as ca
import numpy as np

from safefilter.models import Pendulum
from safefilter.types import DynamicsModel, FloatArray


def test_paper_dynamics_and_euler(rng: np.random.Generator) -> None:
    model = Pendulum()
    assert isinstance(model, DynamicsModel)
    x_sym, u_sym, p_sym, rhs = model.casadi_dynamics()
    assert (x_sym.numel(), u_sym.numel(), p_sym.numel()) == (2, 1, 0)
    symbolic = ca.Function("pendulum_rhs_test", [x_sym, u_sym], [rhs])
    for _ in range(100):
        x = rng.uniform([-np.pi, -5], [np.pi, 5])
        u = rng.uniform(-0.7, 0.7, 1)
        angle, rate = x
        accel = -9.81 / 0.5 * np.sin(angle) + (u[0] - 0.1 * rate) / (0.15 * 0.5**2)
        np.testing.assert_allclose(
            np.asarray(symbolic(x, u)).ravel(), model.derivative(x, u), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            model.euler_step(x, u, 0.02),
            [angle + 0.02 * rate, rate + 0.02 * accel],
            atol=1e-12,
            rtol=0,
        )


def test_rk4_linearization(rng: np.random.Generator) -> None:
    model = Pendulum()
    eps = 1e-6
    for _ in range(20):
        x = rng.uniform([-np.pi, -5], [np.pi, 5])
        u = rng.uniform(-0.7, 0.7, 1)
        dt = rng.uniform(0.01, 0.05)
        a, b = model.linearize(x, u, dt)
        for jac, directions in [(a, np.eye(3)[:2]), (b, np.eye(3)[2:])]:
            for col, direction in enumerate(directions):
                dx, du = eps * direction[:2], eps * direction[2:]
                fd = (model.step(x + dx, u + du, dt) - model.step(x - dx, u - du, dt)) / (2 * eps)
                assert np.linalg.norm(jac[:, col] - fd) / np.linalg.norm(fd) < 1e-6


def test_rk4_for_constant_acceleration() -> None:
    model = Pendulum(g=0.0, length_m=1.0, mass_kg=2.0, eta=0.0)
    x = model.step(np.array([1.0, -0.5]), np.array([0.6]), 0.1)
    np.testing.assert_allclose(x, [1 - 0.05 + 0.3 * 0.1**2 / 2, -0.5 + 0.03], atol=1e-14)


def test_unforced_energy_never_increases(rng: np.random.Generator) -> None:
    def energy(x: FloatArray) -> float:
        return float(0.5 * 0.15 * 0.5**2 * x[1] ** 2 + 0.15 * 9.81 * 0.5 * (1 - np.cos(x[0])))

    model = Pendulum()
    u = np.zeros(1)
    for x in rng.uniform([-np.pi, -5], [np.pi, 5], size=(50, 2)):
        previous = energy(x)
        for _ in range(500):
            x = model.step(x, u, 0.02)
            current = energy(x)
            assert current <= previous + 1e-14
            previous = current
