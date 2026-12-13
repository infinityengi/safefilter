"""M0 toolchain check: acados can generate, compile and solve an OCP from this repo.

This is the double-integrator safety-filter toy from the research guide (§8). It
only proves the toolchain; the real filter is built in M1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.acados


def _build_di_psf(tmp_path: Path, N: int = 20, dt: float = 0.1):  # type: ignore[no-untyped-def]
    import casadi as ca
    from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

    model = AcadosModel()
    model.name = "m0_di_psf"
    x = ca.SX.sym("x", 2)
    u = ca.SX.sym("u", 1)
    u_l = ca.SX.sym("u_l", 1)
    model.x, model.u, model.p = x, u, u_l
    model.disc_dyn_expr = ca.vertcat(x[0] + dt * x[1] + 0.5 * dt**2 * u, x[1] + dt * u)
    model.cost_expr_ext_cost_0 = (u - u_l).T @ (u - u_l)
    model.cost_expr_ext_cost = 1e-6 * u.T @ u

    ocp = AcadosOcp()
    ocp.model = model
    ocp.solver_options.N_horizon = N
    ocp.solver_options.tf = N * dt
    ocp.solver_options.integrator_type = "DISCRETE"
    ocp.cost.cost_type_0 = "EXTERNAL"
    ocp.cost.cost_type = "EXTERNAL"
    ocp.constraints.x0 = np.zeros(2)
    ocp.parameter_values = np.zeros(1)
    ocp.constraints.idxbu = np.array([0])
    ocp.constraints.lbu = np.array([-1.0])
    ocp.constraints.ubu = np.array([1.0])
    ocp.constraints.idxbx = np.array([0, 1])
    ocp.constraints.lbx = np.array([-1.0, -1.0])
    ocp.constraints.ubx = np.array([1.0, 1.0])
    # Terminal safe set: standstill inside the position bounds.
    ocp.constraints.idxbx_e = np.array([0, 1])
    ocp.constraints.lbx_e = np.array([-1.0, 0.0])
    ocp.constraints.ubx_e = np.array([1.0, 0.0])
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.hessian_approx = "EXACT"
    ocp.solver_options.nlp_solver_type = "SQP"
    # acados v0.6.1: codegen settings live in code_gen_options; json_file is a bare file
    # name that is written inside code_export_directory.
    ocp.code_gen_options.code_export_directory = str(tmp_path / "c_generated_code")
    ocp.code_gen_options.json_file = "m0_di_psf.json"
    solver = AcadosOcpSolver(ocp, verbose=False)
    return solver, N


def _filter(solver, N: int, x0: np.ndarray, u_l: float) -> tuple[int, float]:  # type: ignore[no-untyped-def]
    solver.set(0, "lbx", x0)
    solver.set(0, "ubx", x0)
    for i in range(N):
        solver.set(i, "p", np.array([u_l]))
    status = solver.solve()
    return status, float(solver.get(0, "u")[0])


def test_acados_double_integrator_psf_keeps_throttle_policy_safe(tmp_path: Path) -> None:
    dt = 0.1
    solver, N = _build_di_psf(tmp_path, dt=dt)

    # Closed loop: the "planner" always demands strong throttle towards the wall at x = 1.
    # (Not exactly the bound ubu = 1: the interior-point QP stays slightly inside active bounds.)
    x = np.array([0.0, 0.0])
    applied = []
    for _ in range(60):
        status, u = _filter(solver, N, x, u_l=0.8)
        assert status == 0
        applied.append(u)
        x = np.array([x[0] + dt * x[1] + 0.5 * dt**2 * u, x[1] + dt * u])
        assert x[0] <= 1.0 + 1e-6
        assert abs(x[1]) <= 1.0 + 1e-6

    # The filter let the planner accelerate early, then overrode it to brake.
    assert applied[0] == pytest.approx(0.8, abs=1e-4)
    assert min(applied) < 0.0


def test_acados_double_integrator_psf_passes_safe_input_through(tmp_path: Path) -> None:
    solver, N = _build_di_psf(tmp_path)
    status, u = _filter(solver, N, np.array([0.0, 0.0]), u_l=0.1)
    assert status == 0
    assert u == pytest.approx(0.1, abs=1e-4)
