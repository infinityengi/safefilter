from pathlib import Path

import numpy as np
import pytest

from safefilter.config import FilterConfig
from safefilter.constraints import BoxConstraints, BoxTerminalSet
from safefilter.models import Pendulum
from safefilter.solvers import AcadosSolverBackend, CasadiSolverBackend

pytestmark = pytest.mark.acados


def test_pendulum_backend_agreement(tmp_path: Path, rng: np.random.Generator) -> None:
    """Compare converged RK4 OCPs, not the paper's closed-loop Euler episodes.

    Zero is hanging down. Use the paper's 30 deg and 30 deg/s terminal bounds.
    The finite path rate bound is redundant: at +/-15 rad/s damping exceeds
    the maximum combined gravitational and applied torque.
    """
    model = Pendulum()
    config = FilterConfig(horizon=50, n_fine=50, dt_fine=0.02, solver_mode="SQP")
    angle_min, angle_max = np.deg2rad([-90.0, 190.0])
    box = BoxConstraints(
        np.array([angle_min, -15.0]), np.array([angle_max, 15.0]), np.array([-0.7]), np.array([0.7])
    )
    limits = np.deg2rad([30.0, 30.0])
    terminal = BoxTerminalSet(-limits, limits)
    reference = CasadiSolverBackend(model, box, terminal, config)
    backend = AcadosSolverBackend(model, box, terminal, config, build_dir=tmp_path)
    margins = np.zeros((config.horizon + 1, 6))
    needed_braking = False
    for case in range(200):
        if case % 5 == 0:
            # Near the lower angle limit: +0.7 can arrest the outward rate,
            # but a negative first torque would cross the limit at node 1.
            rate = rng.uniform(-0.3, -0.1)
            x0 = np.array([angle_min - 0.25 * config.dt_fine * rate, rate])
            proposal = rng.uniform(-0.7, -0.6, size=1)
        else:
            x0 = rng.uniform([-0.9, -1.4], [1.15, 1.4])
            proposal = rng.uniform(box.u_lower, box.u_upper)
        ref_status, ref_states, ref_inputs = reference.solve(x0, proposal, margins)
        status, states, inputs = backend.solve(x0, proposal, margins)
        case_info = f"case {case}: x0={x0}, proposal={proposal}"
        assert (ref_status, status) == (0, 0), case_info
        for trajectory in (ref_states, states):
            assert np.all(trajectory[-1] >= terminal.x_lower - 1e-8), case_info
            assert np.all(trajectory[-1] <= terminal.x_upper + 1e-8), case_info
        np.testing.assert_allclose(inputs[0], ref_inputs[0], atol=1e-4, rtol=0, err_msg=case_info)
        needed_braking |= abs(ref_inputs[0, 0] - proposal[0]) > 1e-3
    assert needed_braking, "agreement must include intervention on an in-bounds proposal"
