import json
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

pytestmark = pytest.mark.bench
_BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"


@pytest.mark.parametrize("track_source", ["csv", "synthetic_circle"])
def test_demo_uses_logged_trajectories_and_annotates_parquet_rates(
    tmp_path: Path, track_source: str
) -> None:
    pytest.importorskip("matplotlib")
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    angle = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    track_path = tmp_path / "synthetic.csv"
    np.savetxt(
        track_path,
        np.column_stack((30 * np.cos(angle), 30 * np.sin(angle), np.full((16, 2), 3))),
        delimiter=",",
    )
    run_dir, out_dir = tmp_path / "runs", tmp_path / "media"
    variants = {
        "B0_no_filter": [
            ([0.0, 1.0, 4.0], [False, False, False]),
            ([0.5, 1.0], [False, False]),
        ],
        "filtered": [
            ([0.0, 0.5, 1.0], [False, True, True]),
            ([0.0], [True]),
        ],
    }
    for variant, episodes in variants.items():
        (run_dir / variant).mkdir(parents=True)
        for index, (offsets, interventions) in enumerate(episodes):
            path = run_dir / variant / f"episode_{index:04d}.parquet"
            steps = len(offsets)
            pq.write_table(
                pa.table(
                    {
                        "step": list(range(steps)),
                        "s_m": [4.0, 8.0, 13.0][:steps],
                        "n_m": offsets,
                        "off_track": [n > 3 for n in offsets],
                        "intervened": interventions,
                        "progress_m": [4.0] * steps,
                        "solve_time_s": [0.001] * steps,
                    }
                ),
                path,
            )
            path.with_suffix(".manifest.json").write_text(
                json.dumps(
                    {
                        "seeds": {"episode": index + 10},
                        "resolved_config": {
                            "track_source": (
                                str(track_path) if track_source == "csv" else "synthetic_circle"
                            ),
                            "env": {"vehicle_width_m": 1.8},
                            "policy": {"type": "sac", "sha256": "synthetic"},
                        },
                    }
                )
            )

    for script, args in (
        ("summarize_runs.py", []),
        (
            "make_media.py",
            [
                "--out-dir",
                str(out_dir),
                "--filtered",
                "filtered",
                "--corner-start-m",
                "2",
                "--corner-end-m",
                "15",
            ],
        ),
    ):
        result = subprocess.run(
            [sys.executable, str(_BENCHMARKS / script), str(run_dir), *args],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    gif = out_dir / "hero.gif"
    assert 0 < gif.stat().st_size < 5_000_000
    with Image.open(gif) as animation:
        assert animation.is_animated
        assert animation.info["loop"] == 0
        duration_ms = 0
        for frame in range(animation.n_frames):
            animation.seek(frame)
            duration_ms += animation.info["duration"]
        assert 0 < duration_ms <= 5000

    svg = ElementTree.parse(out_dir / "violations_vs_interventions.svg")
    annotations = {text.text for text in svg.iter("{http://www.w3.org/2000/svg}text") if text.text}
    assert {text for text in annotations if text.count("%") == 2} == {
        "B0_no_filter: 0.0%, 50.0%",
        "filtered: 75.0%, 0.0%",
    }
