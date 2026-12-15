import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.acados, pytest.mark.bench]


def _run_final_smoke(tmp_path: Path, *overrides: str) -> Path:
    weights = tmp_path / "weights.npz"
    arrays = {
        "input_mean": np.zeros(5),
        "input_std": np.ones(5),
        "output_mean": np.zeros(3),
        "output_std": np.full(3, 0.01),
        "min_logvar": np.full(3, -8.0),
        "max_logvar": np.ones(3),
        "calibration_scale": np.array([1.5, 2.0, 3.0]),
    }
    for i, (n_in, n_out) in enumerate(((5, 64), (64, 64), (64, 6))):
        arrays[f"weight_{i}"] = np.zeros((2, n_in, n_out))
        arrays[f"bias_{i}"] = np.zeros((2, n_out))
    arrays["bias_2"][:, 1] = [-0.1, 0.1]
    np.savez(weights, **arrays)
    result = subprocess.run(
        [
            sys.executable,
            "benchmarks/run_mc.py",
            "experiment=final_smoke",
            f"output_root={tmp_path}",
            f"experiment.ensemble_path={weights}",
            *overrides,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, "\n".join(result.stderr.splitlines()[-20:])
    return tmp_path / "final_smoke"


def test_full_sqp_converges_on_final_smoke(tmp_path: Path) -> None:
    run = _run_final_smoke(tmp_path, "experiment.variants=[A6_sqp_full]")
    summary = json.loads((run / "A6_sqp_full" / "smoke_summary.json").read_text(encoding="utf-8"))
    assert (summary["episodes"], summary["steps"]) == (2, 16)
    for key in ("solver_failures", "nonzero_status_steps", "non_nominal_steps"):
        assert summary[key] == 0, (key, summary["first_failure"])


def test_final_smoke(tmp_path: Path) -> None:
    run = _run_final_smoke(tmp_path)
    variants = {
        "B0_no_filter",
        "B1_ecbf_qp",
        "B2_nominal_psf",
        "B3_tube_mpc",
        "B4_oracle_mpc",
        "M_full_quad",
        "M_full_mink",
        "A1_no_ens",
        "A2_no_lat",
        "A3_no_est",
        "A4_no_cert",
        "A5_uncal",
        "A6_sqp_full",
    }
    assert {path.name for path in run.iterdir() if path.is_dir()} == variants
    expected_seeds = [
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in np.random.SeedSequence(42).spawn(2)
    ]
    for variant in sorted(variants):
        path = run / variant
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        config = manifest["resolved_config"]
        assert config["variant"] == variant
        assert config["variant_estimation_mode"] == (
            variant not in {"B0_no_filter", "B4_oracle_mpc"}
        )
        assert manifest["seeds"] == {"master": 42, "episodes": expected_seeds}
        assert sorted(item.name for item in path.glob("episode_????.parquet")) == [
            "episode_0000.parquet",
            "episode_0001.parquet",
        ]
        for index, seed in enumerate(expected_seeds):
            sidecar = path / f"episode_{index:04d}.manifest.json"
            assert json.loads(sidecar.read_text(encoding="utf-8"))["seeds"]["episode"] == seed
