import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.acados, pytest.mark.bench]


def test_m8_smoke(tmp_path: Path) -> None:
    weights = tmp_path / "weights.npz"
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
    np.savez(weights, **arrays)
    result = subprocess.run(
        [
            sys.executable,
            "benchmarks/run_mc.py",
            "experiment=m8_smoke",
            f"output_root={tmp_path}",
            f"experiment.ensemble_path={weights}",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, "\n".join(result.stderr.splitlines()[-20:])
    run = tmp_path / "m8_smoke"
    variants = {"L2L3", "M_full_quad", "M_full_mink", "A2_no_lat", "A3_no_est"}
    assert {path.name for path in run.iterdir() if path.is_dir()} == variants
    summaries = {
        variant: json.loads((run / variant / "smoke_summary.json").read_text(encoding="utf-8"))
        for variant in sorted(variants)
    }
    for summary in summaries.values():
        print(json.dumps(summary))
    for variant, summary in summaries.items():
        path = run / variant
        assert summary["variant"] == variant
        episodes = list(path.glob("episode_[0-9][0-9][0-9][0-9].parquet"))
        assert summary["episodes"] == len(episodes) == 10
        assert summary["solver_failures"] == summary["nonzero_status_steps"] == 0, summary
        assert summary["non_nominal_steps"] == summary["violations"] == 0, summary
        assert 0 < summary["step_time_p50_ms"] <= summary["step_time_p99_ms"] < math.inf
        for key in ("margin_min_m", "latency_margin_min_m", "estimation_margin_min_m"):
            assert 0 <= summary[key] < math.inf
        by_delay = summary["latency_margin_max_by_delay_ms"]
        assert set(by_delay) == {"0", "20", "40", "60"}
        assert all(0 <= margin < math.inf for margin in by_delay.values())
        assert by_delay["0"] == 0
        if variant in {"M_full_quad", "M_full_mink", "A3_no_est"}:
            assert max(by_delay.values()) > 0
        else:
            assert max(by_delay.values()) == 0
        if variant in {"M_full_quad", "M_full_mink", "A2_no_lat"}:
            assert summary["estimation_margin_min_m"] > 0
        else:
            assert summary["estimation_margin_min_m"] == 0
