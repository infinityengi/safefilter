import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("B0_no_filter", "B1_ecbf_qp", "B2_nominal_psf", "B3_tube_mpc", "B4_oracle_mpc")
pytestmark = [pytest.mark.bench, pytest.mark.rl]


def test_baselines_log_identical_schemas_and_paired_seeds(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks/run_mc.py"),
            "experiment=baselines_smoke",
            f"output_root={tmp_path}",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, "\n".join(result.stderr.splitlines()[-20:])

    run = tmp_path / "baselines_smoke"
    assert {path.name for path in run.iterdir()} == set(VARIANTS)
    seeds = [
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in np.random.SeedSequence(42).spawn(2)
    ]
    for variant in VARIANTS:
        assert {file.name for file in (run / variant).glob("*.parquet")} == {
            f"episode_{index:04d}{suffix}.parquet"
            for index in range(len(seeds))
            for suffix in ("", ".timing")
        }
        for index, seed in enumerate(seeds):
            for suffix in ("", ".timing"):
                name = f"episode_{index:04d}{suffix}.parquet"
                path = run / variant / name
                table = pq.read_table(path)
                reference = pq.read_schema(run / VARIANTS[0] / f"episode_0000{suffix}.parquet")
                assert table.schema.equals(reference), (variant, name, table.schema, reference)
                if not suffix:
                    assert table.column_names == [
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
                assert table.num_rows > 1
                manifest = json.loads(path.with_suffix(".manifest.json").read_text())
                assert manifest["seeds"] == {"master": 42, "episodes": seeds, "episode": seed}
                if not suffix and variant != VARIANTS[0]:
                    assert any(status != -1 for status in table["solver_status"].to_pylist())
