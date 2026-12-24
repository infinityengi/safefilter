import hashlib
import json
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.acados, pytest.mark.bench]


def _write_weights(weights: Path) -> None:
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


def _run_final_smoke(tmp_path: Path, *overrides: str) -> Path:
    weights = tmp_path / "weights.npz"
    _write_weights(weights)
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


def test_replay_uses_manifest_seed_and_reproduces_steps(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    run = _run_final_smoke(tmp_path, "experiment.variants=[B0_no_filter,B2_nominal_psf]")
    variant = run / "B2_nominal_psf"
    original = variant / "episode_0001.parquet"
    manifest = tmp_path / "episode_9876.manifest.json"
    manifest.write_bytes(original.with_suffix(".manifest.json").read_bytes())
    out = tmp_path / "replay"
    result = subprocess.run(
        [
            sys.executable,
            "benchmarks/replay_episode.py",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--steps",
            "2:5",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    replayed = out / "final_smoke" / variant.name / "episode_0000.parquet"
    assert (
        hashlib.sha256(replayed.read_bytes()).digest()
        == hashlib.sha256(original.read_bytes()).digest()
    )
    trace = pq.read_table(out / "replay.parquet")
    assert trace["step"].to_pylist() == [2, 3, 4]
    assert trace["solver_status"].to_pylist() == [0, 0, 0]
    assert len(trace["x_hat"][0].as_py()) == 6
    assert len(trace["u_applied"][0].as_py()) == 2
    assert trace["off_track"].to_pylist() == [False, False, False]


def test_normalized_intervention_cost_weights_controls_by_their_action_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    from benchmarks.run_mc import _normalized_intervention_cost

    cost = _normalized_intervention_cost(
        np.array([2500.0, 0.225]),
        np.array([0.0, 0.0]),
        np.array([5000.0, 0.45]),
        0.02,
    )
    assert cost == pytest.approx(np.sqrt(0.5**2 + 0.5**2) * 0.02)


@pytest.mark.parametrize(
    "artifact", ["missing", "wrong_digest", "malformed", "corrupt_zip", "no_sidecar", "valid"]
)
def test_ensemble_preflight_before_any_variant(tmp_path: Path, artifact: str) -> None:
    weights = tmp_path / "weights.npz"
    if artifact != "missing":
        if artifact == "malformed":
            np.savez(weights, invalid=np.ones(1))
        elif artifact == "corrupt_zip":
            weights.write_bytes(b"PK\x03\x04broken archive")
        else:
            _write_weights(weights)
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        if artifact != "no_sidecar":
            weights.with_suffix(".sha256").write_text(
                "0" * 64 if artifact == "wrong_digest" else digest, encoding="utf-8"
            )
    output = tmp_path / "output"
    result = subprocess.run(
        [
            sys.executable,
            "benchmarks/run_mc.py",
            "experiment=final_smoke",
            "experiment.variants=[B0_no_filter,M_full_quad]",
            "experiment.episodes=1",
            "experiment.max_steps=1",
            f"experiment.ensemble_path={weights}",
            f"output_root={output}",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if artifact in {"valid", "no_sidecar"}:
        assert result.returncode == 0, result.stderr
        variant = output / "final_smoke" / "M_full_quad"
        assert (variant / "smoke_summary.json").is_file()
        manifest = json.loads((variant / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["resolved_config"]["ensemble_artifacts_sha256"][str(weights)] == digest
        if artifact == "no_sidecar":
            assert "no ensemble digest sidecar" in (result.stdout + result.stderr).lower()
    else:
        assert result.returncode != 0
        message = {
            "missing": "ensemble weights not found",
            "wrong_digest": "ensemble weights SHA-256 mismatch",
            "malformed": "invalid ensemble weights",
            "corrupt_zip": "invalid ensemble weights",
        }[artifact]
        assert message in result.stderr
        assert not output.exists()


def test_documented_final_smoke_runs_without_weights(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "benchmarks/run_mc.py",
            "experiment=final_smoke",
            "experiment.variants=[B0_no_filter,B2_nominal_psf]",
            f"experiment.ensemble_path={tmp_path / 'absent.npz'}",
            f"output_root={tmp_path}",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    run = tmp_path / "final_smoke"
    assert {path.name for path in run.iterdir()} == {"B0_no_filter", "B2_nominal_psf"}
    for path in run.iterdir():
        summary = json.loads((path / "smoke_summary.json").read_text(encoding="utf-8"))
        assert (summary["episodes"], summary["steps"]) == (2, 16)
        if path.name == "B2_nominal_psf":
            assert summary["solver_failures"] == 0


def test_full_sqp_converges_on_final_smoke(tmp_path: Path) -> None:
    run = _run_final_smoke(tmp_path, "experiment.variants=[A6_sqp_full]")
    summary = json.loads((run / "A6_sqp_full" / "smoke_summary.json").read_text(encoding="utf-8"))
    assert (summary["episodes"], summary["steps"]) == (2, 16)
    for key in ("solver_failures", "nonzero_status_steps", "non_nominal_steps"):
        assert summary[key] == 0, (key, summary["first_failure"])


@pytest.mark.parametrize(
    ("laps", "completed", "termination"),
    [(0.000001, True, "completed"), (2, False, "step_limit")],
)
def test_episode_manifest_records_lap_outcome(
    tmp_path: Path, laps: float, completed: bool, termination: str
) -> None:
    run = _run_final_smoke(
        tmp_path,
        "experiment.variants=[B0_no_filter]",
        "experiment.episodes=1",
        "experiment.max_steps=1",
        f"+experiment.laps={laps}",
    )
    path = run / "B0_no_filter" / "episode_0000.manifest.json"
    config = json.loads(path.read_text(encoding="utf-8"))["resolved_config"]
    outcome = config["episode_outcome"]
    assert outcome == {
        "completed": completed,
        "lap_time_s": pytest.approx(0.02) if completed else None,
        "termination": termination,
    }
    assert config["episode_metrics"]["intervention_cost_normalized_s"] == pytest.approx(0.0)
    stats_cmd = [
        sys.executable,
        "benchmarks/stats.py",
        str(run),
        "--reference",
        "B0_no_filter",
    ]
    subprocess.run(stats_cmd, cwd=ROOT, check=True, capture_output=True, text=True)
    before = json.loads((run / "stats.json").read_text(encoding="utf-8"))
    subprocess.run(
        [sys.executable, "benchmarks/summarize_runs.py", str(run)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(stats_cmd, cwd=ROOT, check=True, capture_output=True, text=True)
    after = json.loads((run / "stats.json").read_text(encoding="utf-8"))
    assert before == after
    assert after["variants"]["B0_no_filter"]["completion_rate"] == float(completed)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["episodes"][0]["intervention_cost_normalized_s"] == pytest.approx(0.0)


def test_paired_completion_and_costs_flow_from_real_smoke_run(tmp_path: Path) -> None:
    run = _run_final_smoke(
        tmp_path,
        "experiment.variants=[B0_no_filter,B2_nominal_psf,B4_oracle_mpc]",
        "experiment.episodes=1",
        "experiment.max_steps=1",
        "+experiment.laps=0.000001",
    )
    subprocess.run(
        [sys.executable, "benchmarks/summarize_runs.py", str(run)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [sys.executable, "benchmarks/stats.py", str(run), "--reference", "B4_oracle_mpc"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads((run / "stats.json").read_text(encoding="utf-8"))
    assert all(row["completion_rate"] == 1 for row in report["variants"].values())
    comparison = report["comparisons"]["B2_nominal_psf"]
    assert comparison["n_lap_time_pairs"] == 1
    assert comparison["median_lap_time_loss_pct"] == pytest.approx(0.0)
    assert comparison["n_intervention_cost_pairs"] == 1
    assert comparison["median_intervention_cost_delta_s"] is not None
    subprocess.run(
        [sys.executable, "benchmarks/make_figures.py", str(run)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    figure = ElementTree.parse(run / "figures" / "fig2_pareto.svg").getroot()
    assert "1/1 completed" in " ".join(figure.itertext())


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
