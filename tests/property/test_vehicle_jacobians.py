from collections.abc import Callable

import casadi as ca
import numpy as np
import pytest

from safefilter import models
from safefilter.types import DynamicsModel, FloatArray


def _central_jacobian(fun: Callable[[FloatArray], FloatArray], z: FloatArray) -> FloatArray:
    h = 1e-5
    return np.column_stack([(fun(z + dz) - fun(z - dz)) / (2 * h) for dz in h * np.eye(z.size)])


@pytest.mark.parametrize("kind", ["kinematic", "linear", "pacejka", "low_grip"])
def test_vehicle_jacobians_match_numpy_finite_differences(
    kind: str, rng: np.random.Generator
) -> None:
    model: models.KinematicBicycle | models.DynamicBicycle
    if kind == "kinematic":
        model = models.KinematicBicycle()
        x_bounds = [10.0, 10.0, 3.0, 15.0]
        u_bounds = [2.0, 0.3]
    else:
        model = (
            models.DynamicBicycle(friction=0.65)
            if kind == "low_grip"
            else models.DynamicBicycle(kind)
        )
        x_bounds = [10.0, 10.0, 3.0, 15.0, 0.4, 0.4]
        u_bounds = [2500.0, 0.3]
    assert isinstance(model, DynamicsModel)

    x_sym, u_sym, p_sym, xdot = model.casadi_dynamics()
    rhs = ca.Function(
        "vehicle_derivatives",
        [x_sym, u_sym, p_sym],
        [xdot, ca.jacobian(xdot, x_sym), ca.jacobian(xdot, u_sym)],
    )
    dt = 0.002
    for i in range(100):
        x = rng.uniform(-np.array(x_bounds), x_bounds)
        x[3] = rng.uniform(*((-0.1, 2.4) if i < 50 else (2.4, 15.0)))
        u = rng.uniform(-np.array(u_bounds), u_bounds)
        value, df_dx, df_du = rhs(x, u, [])
        np.testing.assert_allclose(np.asarray(value).ravel(), model.derivative(x, u), atol=1e-12)
        a, b = model.linearize(x, u, dt)
        for actual, expected in [
            (np.asarray(df_dx), _central_jacobian(lambda z, u=u: model.derivative(z, u), x)),
            (np.asarray(df_du), _central_jacobian(lambda z, x=x: model.derivative(x, z), u)),
            (a, _central_jacobian(lambda z, u=u: model.step(z, u, dt), x)),
            (b, _central_jacobian(lambda z, x=x: model.step(x, z, dt), u)),
        ]:
            assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-5
