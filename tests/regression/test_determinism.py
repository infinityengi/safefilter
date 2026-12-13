import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("B0_no_filter", "B2_nominal_psf")
pytestmark = [pytest.mark.bench, pytest.mark.rl]


def test_smoke_replays_paired_episodes_byte_for_byte(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    runs = []
    for replay in ("first", "second"):
        output = tmp_path / replay
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "benchmarks/run_mc.py"),
                "experiment=smoke",
                f"output_root={output}",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, "\n".join(result.stderr.splitlines()[-20:])
        runs.append(output / "smoke")

    assert {path.name for path in runs[0].iterdir()} == set(VARIANTS)
    assert {path.name for path in runs[1].iterdir()} == set(VARIANTS)
    expected = [
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in np.random.SeedSequence(42).spawn(2)
    ]
    for variant in VARIANTS:
        for run in runs:
            assert len(list((run / variant).glob("*.parquet"))) == 4
        for index in range(2):
            name = f"episode_{index:04d}"
            data_files = [run / variant / f"{name}.parquet" for run in runs]
            assert (
                hashlib.sha256(data_files[0].read_bytes()).digest()
                == hashlib.sha256(data_files[1].read_bytes()).digest()
            )
            for data in data_files:
                timing = data.with_suffix(".timing.parquet")
                for parquet in (data, timing):
                    manifest = json.loads(parquet.with_suffix(".manifest.json").read_text())
                    seeds = manifest["seeds"]
                    assert seeds["master"] == 42
                    assert seeds["episodes"] == expected
                    assert seeds["episode"] == expected[index]
                table = pq.read_table(data)
                assert pq.read_metadata(timing).num_rows == table.num_rows > 1
                assert "solve_time_s" not in table.column_names
                assert "total_time_s" not in table.column_names
                statuses = table["solver_status"].to_pylist()
                if variant == "B0_no_filter":
                    assert set(statuses) == {-1}
                else:
                    assert any(status != -1 for status in statuses)
