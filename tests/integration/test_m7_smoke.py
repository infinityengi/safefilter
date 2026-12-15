import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.acados, pytest.mark.bench]


def _write_smoke_weights(path: Path) -> None:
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


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp_path = tmp_path_factory.mktemp("m7_smoke")
    weights = tmp_path / "weights.npz"
    _write_smoke_weights(weights)
    result = subprocess.run(
        [
            sys.executable,
            "benchmarks/run_mc.py",
            "experiment=m7_smoke",
            "experiment.episodes=2",
            f"output_root={tmp_path}",
            f"experiment.ensemble_path={weights}",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, "\n".join(result.stderr.splitlines()[-20:])
    return tmp_path / "m7_smoke"


def _summary(run: Path, variant: str) -> dict[str, float]:
    return json.loads((run / variant / "smoke_summary.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_m7_smoke(smoke_run: Path) -> None:
    tightened = {"L0", "L1", "L2L3"}
    nominal = "B2_nominal_psf"
    variants = tightened | {nominal}
    assert {path.name for path in smoke_run.iterdir() if path.is_dir()} == variants
    for variant in sorted(variants):
        summary = _summary(smoke_run, variant)
        assert summary["variant"] == variant
        assert summary["episodes"] == 2
        assert summary["steps"] > 0
        if variant == nominal:
            assert summary["margin_min_m"] == 0
            assert summary["margin_mean_m"] == 0
        else:
            assert summary["margin_min_m"] > 0, summary
            assert summary["solver_failures"] == 0, summary


@pytest.mark.parametrize("variant", ["L0", "L1", "L2L3"])
def test_m7_smoke_filter_solves_nominally(smoke_run: Path, variant: str) -> None:
    # solver_failures alone is vacuous: PLAN_EXHAUSTED masks SOLVER_FAILED; check status and mode.
    summary = _summary(smoke_run, variant)
    assert summary["nonzero_status_steps"] == 0, summary
    assert summary["non_nominal_steps"] == 0, summary
