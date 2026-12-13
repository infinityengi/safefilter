from pathlib import Path

import numpy as np
import pytest

from safefilter.config import FilterConfig
from safefilter.constraints import BoxConstraints, StandstillTerminalSet
from safefilter.models import DoubleIntegrator
from safefilter.solvers import AcadosSolverBackend, CasadiSolverBackend
from safefilter.types import ReasonCode

pytestmark = pytest.mark.acados


def test_backend_agreement(tmp_path: Path, rng: np.random.Generator) -> None:
    config = FilterConfig(horizon=10, n_fine=5, dt_fine=0.1, dt_coarse=0.15)
    box = BoxConstraints(
        x_lower=np.array([-1.0, -2.0]),
        x_upper=np.array([1.0, 2.0]),
        u_lower=np.array([-1.0]),
        u_upper=np.array([1.0]),
    )
    model, terminal = DoubleIntegrator(), StandstillTerminalSet(box)
    reference = CasadiSolverBackend(model, box, terminal, config)
    backend = AcadosSolverBackend(model, box, terminal, config, build_dir=tmp_path)
    margins = np.zeros((config.horizon + 1, 6))
    stops = np.cumsum(config.time_steps)
    needed_braking = False
    for case in range(200):
        # A constant acceleration to rest at this node, then zero, is a feasible witness.
        t_stop = rng.choice(stops)
        velocity = rng.uniform(-1.0, 1.0) * t_stop
        travel = 0.5 * velocity * t_stop
        position = rng.uniform(-1.0 - min(0.0, travel), 1.0 - max(0.0, travel))
        x0 = np.array([position, velocity])
        proposal = rng.uniform(-1.6, 1.6, size=1)
        ref_status, _, ref_inputs = reference.solve(x0, proposal, margins)
        status, states, inputs = backend.solve(x0, proposal, margins)
        assert (ref_status, status) == (0, 0), (case, x0, proposal)
        assert backend.reason is ReasonCode.OK
        assert backend.solve_time_s > 0.0
        assert inputs.shape == (config.horizon, 1)
        assert states.shape == (config.horizon + 1, 2)
        np.testing.assert_allclose(states[0], x0, atol=1e-8, rtol=0)
        assert abs(states[-1, 1]) < 1e-8
        assert np.all(inputs >= box.u_lower - 1e-8)
        assert np.all(inputs <= box.u_upper + 1e-8)
        np.testing.assert_allclose(
            np.clip(inputs[0], box.u_lower, box.u_upper),
            np.clip(ref_inputs[0], box.u_lower, box.u_upper),
            atol=1e-4,
            rtol=0,
            err_msg=f"case {case}: x0={x0}, proposal={proposal}",
        )
        needed_braking |= abs(ref_inputs[0, 0] - np.clip(proposal[0], -1, 1)) > 1e-3
    assert needed_braking, "sample must exercise more than clipping to the input box"

    status, states, inputs = backend.solve(np.array([np.nan, 0.0]), proposal, margins)
    assert status == 1
    assert backend.reason is ReasonCode.NAN_INPUT
    assert backend.solve_time_s == 0.0
    assert np.isnan(states).all()
    assert np.isnan(inputs).all()

    # In the state box but unable to brake before crossing the wall.
    status, states, inputs = backend.solve(np.array([0.99, 1.0]), proposal, margins)
    assert status != 0
    assert backend.reason is ReasonCode.SOLVER_FAILED
    assert backend.solve_time_s > 0.0
    assert np.isnan(states).all()
    assert np.isnan(inputs).all()
    status, _, inputs = backend.solve(np.zeros(2), np.array([0.3]), margins)
    assert status == 0
    assert inputs[0, 0] == pytest.approx(0.3, abs=1e-6)
