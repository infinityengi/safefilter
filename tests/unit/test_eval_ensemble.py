import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from safefilter.types import FloatArray


@pytest.mark.parametrize(
    ("inside", "outside", "expected"),
    [
        ([0, 1, 2], [1, 2, 2, 3], 19 / 24),
        ([0, 1, 1], [0, 1, 1], 0.5),
        ([0, 1], [2, 3, 4], 1.0),
    ],
)
def test_rank_auc_matches_pairwise_reference(
    monkeypatch: pytest.MonkeyPatch, inside: list[int], outside: list[int], expected: float
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks.eval_ensemble import auroc

    reference = sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in outside
        for negative in inside
    ) / (len(inside) * len(outside))
    assert reference == pytest.approx(expected)
    assert auroc(np.array(inside, dtype=float), np.array(outside, dtype=float)) == reference


@pytest.fixture
def ensemble_dir(tmp_path: Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from safefilter.learn.dataset import INPUT_COLUMNS, TARGET_COLUMNS

    def write(name: str, episode: int, speed: float, targets: FloatArray) -> None:
        x = np.zeros((len(targets), 5))
        x[:, 0] = speed
        table = pa.table(
            {
                "episode_id": [episode] * len(targets),
                "regime": ["wet" if name == "ood_wet" else "nominal"] * len(targets),
                "friction": [0.5 if name == "ood_wet" else 0.95] * len(targets),
                **dict(zip(INPUT_COLUMNS, x.T, strict=True)),
                **dict(zip(TARGET_COLUMNS, targets.T, strict=True)),
            }
        )
        pq.write_table(table, tmp_path / f"{name}.parquet")

    zero = np.zeros((120, 3))
    held_out = np.full((100, 3), 1.2)
    held_out[:5, 0] = held_out[:10, 1] = 2.0
    write("train", 1, 0.0, zero)
    write("calibration", 2, 0.0, np.broadcast_to(np.linspace(0, 2, 120)[:, None], zero.shape))
    write("heldout", 3, 0.0, held_out)
    write("renamed", 2, 0.0, held_out)
    write("ood_hockenheim", 4, 0.0, zero)
    write("ood_nuerburgring", 5, 0.0, zero)
    write("ood_wet", 6, 2.0, zero)

    w0, w1, w2 = (np.zeros((5, a, b)) for a, b in ((5, 64), (64, 64), (64, 6)))
    w0[:, 0, 0] = w1[:, 0, 0] = 1.0
    w2[:3, 0, :3] = 4 * np.eye(3)
    np.savez(
        tmp_path / "weights.npz",
        input_mean=np.zeros(5),
        input_std=np.ones(5),
        output_mean=np.zeros(3),
        output_std=np.ones(3),
        min_logvar=np.full(3, -20.0),
        max_logvar=np.zeros(3),
        calibration_scale=np.full(3, 2.0),
        weight_0=w0,
        weight_1=w1,
        weight_2=w2,
        bias_0=np.zeros((5, 64)),
        bias_1=np.zeros((5, 64)),
        bias_2=np.zeros((5, 6)),
    )
    hashes = {
        name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        for name in ("train.parquet", "calibration.parquet")
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "resolved_config": {
                    "dataset_dir": str(tmp_path),
                    "dataset_sha256": hashes,
                    "joint_coverage": 0.95,
                }
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def _run(ensemble_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "benchmarks/eval_ensemble.py", str(ensemble_dir), *args],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


@pytest.mark.bench
@pytest.mark.parametrize("name", ["train.parquet", "calibration.parquet", "renamed.parquet"])
def test_coverage_refuses_training_or_calibration_episodes(ensemble_dir: Path, name: str) -> None:
    result = _run(ensemble_dir, "--held-out", str(ensemble_dir / name))
    assert result.returncode != 0
    assert "disjoint" in result.stderr
    assert not (ensemble_dir / "eval.json").exists()


@pytest.mark.bench
def test_evaluation_refuses_a_replacement_calibration_split(ensemble_dir: Path) -> None:
    replacement = (ensemble_dir / "renamed.parquet").read_bytes()
    (ensemble_dir / "calibration.parquet").write_bytes(replacement)
    result = _run(ensemble_dir)
    assert result.returncode != 0
    assert "training manifest SHA-256" in result.stderr
    assert not (ensemble_dir / "eval.json").exists()


@pytest.mark.bench
@pytest.mark.parametrize(
    ("regime", "friction"),
    [("nominal", 0.5), ("wet", 0.95), ("wet", float("nan")), ("wet", 0.0)],
)
def test_evaluator_rejects_mislabeled_wet_data(
    ensemble_dir: Path, regime: str, friction: float
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = ensemble_dir / "ood_wet.parquet"
    table = pq.read_table(path)
    table = table.set_column(
        table.schema.get_field_index("regime"), "regime", pa.array([regime] * len(table))
    )
    table = table.set_column(
        table.schema.get_field_index("friction"), "friction", pa.array([friction] * len(table))
    )
    pq.write_table(table, path)
    result = _run(ensemble_dir)
    assert result.returncode != 0
    assert "wet" in result.stderr.lower()
    assert not (ensemble_dir / "eval.json").exists()


@pytest.mark.bench
def test_evaluator_rejects_wet_data_without_metadata_columns(ensemble_dir: Path) -> None:
    import pyarrow.parquet as pq

    path = ensemble_dir / "ood_wet.parquet"
    table = pq.read_table(path).drop(["regime", "friction"])
    pq.write_table(table, path)
    result = _run(ensemble_dir)
    assert result.returncode != 0
    assert "wet" in result.stderr.lower()
    assert not (ensemble_dir / "eval.json").exists()


@pytest.mark.bench
def test_evaluator_reports_heldout_metrics_and_writes_figure(ensemble_dir: Path) -> None:
    pytest.importorskip("matplotlib")
    result = _run(ensemble_dir)
    assert result.returncode == 0, result.stderr
    assert "must not relax constraints" in result.stderr
    report = json.loads((ensemble_dir / "eval.json").read_text(encoding="utf-8"))
    coverage = report["coverage"]
    assert coverage["samples"] == 100
    assert coverage["joint"] == 0.90
    assert coverage["by_dimension"] == {
        "v_x": {"observed": 0.95, "within_target": True},
        "v_y": {"observed": 0.90, "within_target": False},
        "omega": {"observed": 1.0, "within_target": False},
    }
    assert report["ood_auroc"] == {"hockenheim": 0.5, "nuerburgring": 0.5, "wet": 1.0}
    assert report["wet_certainty"]["relative_drop"] > 0.4
    assert report["wet_certainty"]["passes_target"]
    assert (ensemble_dir / "reliability.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "<svg" in (ensemble_dir / "reliability.svg").read_text(encoding="utf-8")
