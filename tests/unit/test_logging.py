import hashlib
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from safefilter import FilterMode, ReasonCode, RunManifest, StepRecord, StepRecordRingBuffer

pytestmark = pytest.mark.bench


def test_core_import_leaves_pyarrow_unloaded() -> None:
    subprocess.run(
        [sys.executable, "-c", "import sys, safefilter; assert 'pyarrow' not in sys.modules"],
        check=True,
    )


def test_flush_keeps_latest_records_in_order_and_separates_timing(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    manifest = RunManifest("abc", False, {"horizon": 2}, "lock-hash", {"master": 7}, "absent", {})
    paths = [tmp_path / f"run{i}.parquet" for i in range(3)]
    for path, solve_time in zip(paths, (0.001, 0.001, 0.004), strict=True):
        buffer = StepRecordRingBuffer(capacity=2)
        record = StepRecord(
            step=0,
            mode=FilterMode.BACKUP_TAIL,
            reason=ReasonCode.SOLVER_FAILED,
            intervened=True,
            intervention_norm=0.5,
            solver_status=4,
            min_certainty=0.25,
            solve_time_s=solve_time,
            total_time_s=2 * solve_time,
        )
        for step in range(3):
            sample = replace(record, step=step)
            if step == 2:
                sample = replace(
                    sample, off_track=True, progress_m=-0.1, s_m=20.0, n_m=-4.0, speed_mps=5.0
                )
            buffer.append(sample)
        buffer.flush(path, manifest)

    assert len({hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}) == 1
    data = pq.read_table(paths[0])
    assert data.column_names == [
        "step",
        "mode",
        "reason",
        "intervened",
        "intervention_norm",
        "solver_status",
        "min_certainty",
        "off_track",
        "progress_m",
        "s_m",
        "n_m",
        "speed_mps",
    ]
    assert data.select(data.column_names[:7]).to_pydict() == {
        "step": [1, 2],
        "mode": [1, 1],
        "reason": ["solver_failed", "solver_failed"],
        "intervened": [True, True],
        "intervention_norm": [0.5, 0.5],
        "solver_status": [4, 4],
        "min_certainty": [0.25, 0.25],
    }
    assert data["off_track"].to_pylist() == [False, True]
    for name, value in {"progress_m": -0.1, "s_m": 20.0, "n_m": -4.0, "speed_mps": 5.0}.items():
        default, actual = data[name].to_pylist()
        assert math.isnan(default)
        assert actual == value
    for path, solve_time in zip(paths, (0.001, 0.001, 0.004), strict=True):
        timing_path = path.with_suffix(".timing.parquet")
        timing = pq.read_table(timing_path)
        assert timing.column_names == ["step", "solve_time_s", "total_time_s"]
        assert timing.to_pydict() == {
            "step": [1, 2],
            "solve_time_s": [solve_time, solve_time],
            "total_time_s": [2 * solve_time, 2 * solve_time],
        }
        for output in (path, timing_path):
            metadata = pq.read_metadata(output)
            assert metadata.row_group(0).column(0).compression == "ZSTD"
            sidecar = json.loads(output.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            assert sidecar["resolved_config"] == {"horizon": 2}
            assert sidecar["seeds"] == {"master": 7}


def test_empty_flush_preserves_typed_schema(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "empty.parquet"
    manifest = RunManifest("abc", False, {}, "lock-hash", {}, "absent", {})
    StepRecordRingBuffer(capacity=2).flush(path, manifest)

    data = pq.read_table(path)
    assert data.num_rows == 0
    assert data.schema.field("reason").type == pa.string()
    assert data.schema.field("off_track").type == pa.bool_()
    for name in ("progress_m", "s_m", "n_m", "speed_mps"):
        assert data.schema.field(name).type == pa.float64()
    assert pq.read_table(path.with_suffix(".timing.parquet")).num_rows == 0
