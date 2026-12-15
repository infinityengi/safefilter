from pathlib import Path
from time import monotonic

import numpy as np
import pytest

from safefilter import FilterConfig, SafetyFilter
from safefilter.constraints import LowSpeedTerminalSet, SteadyCorneringTerminalSet, TrackCorridor
from safefilter.models import FrenetBicycle
from safefilter.solvers import AcadosRacingBackend
from safefilter.tightening import ConstantSchedule, EnsembleTube, GeometricSchedule
from safefilter.types import FilterMode, TighteningModule
from safefilter.uncertainty import NumpyEnsemble

pytestmark = pytest.mark.acados


def _smoke_ensemble(path: Path, n_nodes: int) -> NumpyEnsemble:
    arrays = {
        "input_mean": np.zeros(5),
        "input_std": np.ones(5),
        "output_mean": np.zeros(3),
        "output_std": np.full(3, 0.01),
        "min_logvar": np.full(3, -8.0),
        "max_logvar": np.ones(3),
        "calibration_scale": np.ones(3),
    }
    for i, (n_in, n_out) in enumerate(((5, 64), (64, 64), (64, 6))):
        arrays[f"weight_{i}"] = np.zeros((2, n_in, n_out))
        arrays[f"bias_{i}"] = np.zeros((2, n_out))
    arrays["bias_2"][:, 1] = [-0.1, 0.1]
    np.savez(path, **arrays)
    return NumpyEnsemble(path, n_nodes=n_nodes)


@pytest.mark.parametrize("variant", ["L0", "L1", "L2L3"])
def test_tightening_racing_smoke(tmp_path: Path, variant: str) -> None:
    learned = variant == "L2L3"
    config = FilterConfig(
        horizon=10,
        n_fine=10,
        deadline_s=1.0,
        use_ensemble_tightening=learned,
        use_certainty_constraint=learned,
    )
    model = FrenetBicycle()
    terminal = SteadyCorneringTerminalSet(
        LowSpeedTerminalSet(5.0, 0.25, 0.12, mu_min=0.7, kappa_max=0.08)
    )
    solver = AcadosRacingBackend(
        model,
        TrackCorridor(1.8),
        terminal,
        np.array([-3500.0, -0.45]),
        np.array([3000.0, 0.45]),
        config,
        build_dir=tmp_path,
    )
    n, count = config.horizon, solver.margin_count
    tightening: TighteningModule
    if variant == "L0":
        tightening = ConstantSchedule(n, count, 0.03)
    elif variant == "L1":
        tightening = GeometricSchedule(n, count, 1 / n, 0.99)
    else:
        ensemble = _smoke_ensemble(tmp_path / "weights.npz", n + 1)
        gain = np.zeros((2, 6))
        tightening = EnsembleTube(ensemble, model, config.time_steps, lambda _: gain, count)
    x = np.r_[0.0, terminal.section(0.0)[0]]
    proposal = terminal.control(x, 0.0)
    psf = SafetyFilter(model, solver, lambda _: proposal, (tightening,), config)
    context = {"params": np.tile([0.0, 2.0, 2.0], (n + 1, 1))}
    psf.reset(x)

    for _ in range(8):
        result = psf.filter(x, proposal, monotonic(), context=context)
        assert np.isfinite(result.margins).all()
        assert (np.max(result.margins, axis=0) > 0).all()
        assert result.solver_status == 0
        assert result.mode is FilterMode.NOMINAL
        if learned:
            assert config.certainty_threshold < result.min_certainty < 1.0
        else:
            assert result.min_certainty == 1.0
        x = model.step(x, result.u_safe, config.dt_fine)
