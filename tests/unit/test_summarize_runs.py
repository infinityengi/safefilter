import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
from scipy.stats import binomtest

pytestmark = pytest.mark.bench
_SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "summarize_runs.py"


def _write_episode(
    path: Path, off_track: list[bool], *, missing: str = "", inline_timing: bool = False
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    steps = len(off_track)
    columns = {
        "step": list(range(steps)),
        "off_track": off_track,
        "progress_m": [1.0, -0.5, 0.0][:steps],
        "intervened": [False, True, False][:steps],
        "s_m": [1.0, 0.5, 0.5][:steps],
    }
    timing = {"step": columns["step"], "solve_time_s": [0.001, 0.003, 0.005][:steps]}
    if inline_timing:
        columns.update(timing)
    else:
        pq.write_table(pa.table(timing), path.with_suffix(".timing.parquet"))
    columns.pop(missing, None)
    pq.write_table(pa.table(columns), path)


def _run(run_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), str(run_dir), *args], capture_output=True, text=True
    )


def test_summary_counts_episodes_and_matches_exact_intervals(tmp_path: Path) -> None:
    by_variant = {
        "clean": [[False], [False, False]],
        "mixed": [[False], [True, True, False]],
        "all": [[True], [False, True]],
    }
    for variant, episodes in by_variant.items():
        for index, off_track in enumerate(episodes):
            path = tmp_path / variant / f"episode_{index:04d}.parquet"
            _write_episode(path, off_track, inline_timing=(variant == "clean"))

    result = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    summary = json.loads((tmp_path / "summary.json").read_text())
    rows = {row["variant"]: row for row in summary["variants"]}
    assert set(rows) == set(by_variant)
    for variant, count in (("clean", 0), ("mixed", 1), ("all", 2)):
        row = rows[variant]
        assert row["episodes"] == 2
        assert row["violating_episodes"] == count
        assert row["episode_violation_rate"] == pytest.approx(count / 2, abs=1e-12, rel=0)
        exact = binomtest(count, 2).proportion_ci(method="exact")
        assert (row["ci95_low"], row["ci95_high"]) == pytest.approx(exact, abs=1e-12, rel=0)

    mixed = rows["mixed"]
    assert mixed["violation_steps"] == 2
    assert mixed["violation_duration_s"] == pytest.approx(0.04)
    assert mixed["mean_progress_mps"] == pytest.approx((50.0 + 0.5 / 0.06) / 2)
    assert mixed["intervention_rate"] == pytest.approx(0.25)
    assert mixed["solve_time_p50_s"] == pytest.approx(0.002)
    assert mixed["solve_time_p99_s"] == pytest.approx(0.00494)
    assert {(row["variant"], row["episode"]) for row in summary["episodes"]} == {
        (variant, f"episode_{index:04d}")
        for variant, episodes in by_variant.items()
        for index in range(len(episodes))
    }
    with (tmp_path / "summary.csv").open(newline="") as stream:
        assert {row["variant"]: int(row["episodes"]) for row in csv.DictReader(stream)} == {
            "clean": 2,
            "mixed": 2,
            "all": 2,
        }
    assert "Clopper-Pearson" in result.stdout


@pytest.mark.parametrize("column", ["off_track", "progress_m", "intervened", "solve_time_s"])
def test_missing_required_columns_fail_with_a_value_error(tmp_path: Path, column: str) -> None:
    _write_episode(
        tmp_path / "baseline" / "episode_0000.parquet", [True], missing=column, inline_timing=True
    )

    result = _run(tmp_path)
    assert result.returncode != 0
    assert "ValueError:" in result.stderr
    assert "must" in result.stderr
    assert column in result.stderr


def test_plot_uses_logged_positions_and_track_provenance(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    path = tmp_path / "baseline" / "episode_0000.parquet"
    _write_episode(path, [True, False])
    path.with_suffix(".manifest.json").write_text(
        json.dumps({"resolved_config": {"track_source": "synthetic_circle"}})
    )

    result = _run(tmp_path, "--plot")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "violations_vs_s.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
