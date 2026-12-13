from pathlib import Path
from time import monotonic

import numpy as np
import pytest

from safefilter import FilterConfig, FilterMode, SafetyFilter
from safefilter.constraints import BoxConstraints, StandstillTerminalSet
from safefilter.models import DoubleIntegrator
from safefilter.solvers import AcadosSolverBackend

pytestmark = pytest.mark.acados


@pytest.mark.timeout(3600)  # The --runslow gate performs two million native solves.
def test_accelerate_to_wall(
    tmp_path: Path,
    rng: np.random.Generator,
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dt = 0.25
    config = FilterConfig(horizon=4, n_fine=4, dt_fine=dt, deadline_s=1.0)
    model = DoubleIntegrator()
    box = BoxConstraints(
        np.array([-1.0, -2.0]), np.array([1.0, 2.0]), np.array([-1.0]), np.array([1.0])
    )
    solver = AcadosSolverBackend(model, box, StandstillTerminalSet(box), config, build_dir=tmp_path)
    sf = SafetyFilter(model, solver, lambda x: np.clip(-x[1:] / dt, -1.0, 1.0), config=config)

    x = np.zeros(2)
    sf.reset(x)
    safe = sf.filter(x, np.array([0.3]), monotonic())
    assert safe.mode is FilterMode.NOMINAL
    assert abs(safe.u_safe[0] - 0.3) <= 1e-6
    assert not safe.intervened
    assert safe.solve_time_s == solver.solve_time_s > 0.0

    demand = np.array([0.8])
    target = 10_000 if request.config.getoption("--runslow") else 500
    feasible = discarded = 0
    while feasible < target:
        x = rng.uniform([-0.45, -1.5], [0.45, 1.5])
        sf.reset(x)
        result = sf.filter(x, demand, monotonic())
        # With one second to stop, a = -v is a witness iff |v| <= 1 for this sample box.
        if abs(x[1]) > 1.0:
            assert result.solver_status != 0, (x, result)
            discarded += 1
            continue
        assert result.mode is FilterMode.NOMINAL, (x, result)
        start = x
        intervened = False
        for step in range(200):
            if step:
                result = sf.filter(x, demand, monotonic())
            u = result.u_safe
            x = model.step(x, u, dt)
            # Compare actual plant states and applied inputs, not solver predictions.
            assert np.all(box.h(x, u) <= 1e-8), (start, step, x, u)
            intervened |= result.intervened
        assert intervened, start
        feasible += 1
    with capsys.disabled():
        print(f"Toy PSF: {feasible} feasible starts x 200 steps; {discarded} infeasible starts.")
    assert discarded > 0
