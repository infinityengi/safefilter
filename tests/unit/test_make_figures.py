import json
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

pytestmark = pytest.mark.bench
_SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "make_figures.py"
_VARIANTS = ("B0_no_filter", "B4_oracle_mpc", "M_full_quad")


def _write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _svg_text(path: Path) -> str:
    return " ".join(ElementTree.parse(path).getroot().itertext())


@pytest.fixture
def benchmark_run(tmp_path: Path) -> tuple[Path, dict, list, dict]:
    pytest.importorskip("matplotlib")
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    from matplotlib.image import imsave

    run = tmp_path / "run"
    run.mkdir()
    angle = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    track = run / "track.csv"
    np.savetxt(
        track,
        np.column_stack((30 * np.cos(angle), 30 * np.sin(angle), np.full((16, 2), 3))),
        delimiter=",",
    )
    episodes, variants, stats = [], [], {}
    for i, variant in enumerate(_VARIANTS):
        (run / variant).mkdir()
        violations = 2 if not i else 0
        stats[variant] = {
            "observed_episodes": 2,
            "violating_episodes": violations,
            "violation_ci95": [0.12, 0.96] if violations else [0.0, 0.81],
            "failed_seeds": [77] if not i else [],
            "missing_seeds": [],
            "adverse_episodes": violations,
        }
        variants.append({"variant": variant, "intervention_rate": i / 13})
        for j, seed in enumerate((77, 89)):
            episode = f"episode_{j:04d}"
            episodes.append(
                {
                    "variant": variant,
                    "episode": episode,
                    "lap_time_s": None if (i, j) == (0, 0) else 32 + i + j,
                    "friction_mu": 0.71 + j / 5,
                }
            )
            path = run / variant / episode
            _write(
                path.with_suffix(".manifest.json"),
                {
                    "resolved_config": {
                        "track_source": str(track),
                        "env": {"vehicle_width_m": 1.8},
                    },
                    "seeds": {"episode": seed},
                },
            )
            pq.write_table(
                pa.table({"s_m": [0.0, 1.0, 2.0], "n_m": [0.0, 0.1, 0.2]}),
                path.with_suffix(".parquet"),
            )
            pq.write_table(
                pa.table(
                    {
                        "solve_time_s": [0.001, 0.003, 0.004],
                        "total_time_s": [0.002, 0.004, 0.006],
                    }
                ),
                path.with_suffix(".timing.parquet"),
            )
    comparisons = {_VARIANTS[-1]: {"n_pairs": 2, "mcnemar_pvalue_holm": 0.7345}}
    _write(
        run / "stats.json",
        {
            "reference": _VARIANTS[1],
            "variants": stats,
            "comparisons": comparisons,
        },
    )
    _write(run / "summary.json", {"variants": variants, "episodes": episodes})
    imsave(run / "rviz.png", np.ones((8, 8, 3)))
    _write(
        run / "figure_summary.json",
        {
            "ablations": [
                {
                    "variant": _VARIANTS[-1],
                    "regime": regime,
                    "violation_rate": rate,
                    "max_excursion_m": excursion,
                }
                for regime, rate, excursion in (
                    ("Nominal", 0.0, 0.0),
                    ("60 ms latency", 0.2, 0.15),
                    ("Low friction + GNSS tunnel", 0.4, 0.27),
                )
            ],
            "reliability": [{"nominal": 0.85, "empirical": 0.79, "series": "Joint residuals"}],
            "lap": {
                "time_s": [0, 1, 2],
                "wet_patch": [1, 2],
                "certainty": [0.9, 0.4, 0.3],
                "margin_m": [0.1, 0.14, 0.2],
                "proposed_steer_rad": [0.1, 0.3, 0.4],
                "filtered_steer_rad": [0.1, 0.2, 0.2],
                "proposed_throttle": [0.2, 0.5, 0.4],
                "filtered_throttle": [0.2, 0.3, 0.2],
                "margins_m": {"Latency": [0.05, 0.05, 0.05], "Model": [0.03, 0.06, 0.1]},
            },
            "timing_stages_s": {_VARIANTS[-1]: {"Preparation": 0.001, "Solve": 0.003}},
            "nav": {
                "rviz_image": "rviz.png",
                "trials": [
                    {
                        "variant": "filtered",
                        "min_obstacle_distance_m": distance,
                        "solve_time_s": 0.002,
                    }
                    for distance in (0.25, 0.5, 0.7)
                ],
            },
        },
    )
    return run, stats, variants, comparisons


def test_renders_all_figures_and_transcribes_stats(benchmark_run: tuple, tmp_path: Path) -> None:
    run, stats, variants, comparisons = benchmark_run
    out = tmp_path / "docs"
    subprocess.run([sys.executable, str(_SCRIPT), str(run), "--out", str(out)], check=True)
    expected = {
        "fig1_track": "Seed 77",
        "fig2_pareto": "M_full_quad",
        "fig3_ablation": "Low friction + GNSS tunnel",
        "fig4_calibration": "Joint residuals",
        "fig5_timing": "p50 3, p99 4 ms",
        "fig6_interventions": "Proposed",
        "fig7_navigation": "filtered (n=3)",
        "figS1_lap_time_friction": "B4_oracle_mpc",
        "figS2_margins": "Latency",
        "figS3_solve_time_histogram": "p99: 4 ms",
    }
    assert {path.stem for path in out.glob("*.svg")} == expected.keys()
    for name, label in expected.items():
        svg = _svg_text(out / f"{name}.svg")
        assert label in svg
        assert "No recorded" not in svg
    assert not (run / "figures").exists()

    text = (out / "results.md").read_text(encoding="utf-8")
    for variant, row in stats.items():
        rate = row["violating_episodes"] / row["observed_episodes"]
        cells = [variant, json.dumps(rate), *(json.dumps(value) for value in row.values())]
        assert "| " + " | ".join(cells) + " |" in text
    for row in variants:
        assert f"| {row['variant']} | {row['intervention_rate']} |" in text
    for variant, row in comparisons.items():
        assert f"| {variant} | {row['n_pairs']} | {row['mcnemar_pvalue_holm']} |" in text


def test_missing_measurements_are_labeled(benchmark_run: tuple) -> None:
    run, _, _, _ = benchmark_run
    (run / "figure_summary.json").unlink()
    subprocess.run([sys.executable, str(_SCRIPT), str(run)], check=True)
    out = run / "figures"
    assert "No recorded reliability curve" in _svg_text(out / "fig4_calibration.svg")
    assert "No recorded RViz corridor overlay" in _svg_text(out / "fig7_navigation.svg")
    timing = _svg_text(out / "fig5_timing.svg")
    assert "p50 3, p99 4 ms" in timing
    assert "Other filter time" in timing
    assert (out / "results.md").stat().st_size > 0


def test_renders_run_mc_layout_without_summary_json(benchmark_run: tuple) -> None:
    run, _, _, _ = benchmark_run
    (run / "summary.json").unlink()
    for variant in _VARIANTS:
        for log in (run / variant).glob("*.parquet"):
            if not log.name.endswith(".timing.parquet"):
                log.rename(log.with_name(f"episode_{log.stem}.parquet"))
                log.with_suffix(".manifest.json").rename(
                    log.with_name(f"episode_{log.stem}.manifest.json")
                )
        _write(run / variant / "smoke_summary.json", {"variant": variant, "episodes": 2})
    subprocess.run([sys.executable, str(_SCRIPT), str(run)], check=True)
    results = (run / "figures" / "results.md").read_text(encoding="utf-8")
    assert "## Run summary" in results
    assert f"| {_VARIANTS[0]} |" in results


def test_run_mc_figure_summary_reads_recorded_completion(
    benchmark_run: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks.make_figures import _read_run_mc_summary

    run, _, _, _ = benchmark_run
    for variant in _VARIANTS:
        for path in (run / variant).glob("*.parquet"):
            if not path.name.endswith(".timing.parquet"):
                manifest = path.with_suffix(".manifest.json")
                data = json.loads(manifest.read_text())
                data["resolved_config"]["episode_outcome"] = {
                    "completed": True,
                    "lap_time_s": 1.5,
                    "termination": "completed",
                }
                _write(manifest, data)
                path.rename(path.with_name(f"episode_{path.stem}.parquet"))
                manifest.rename(manifest.with_name(f"episode_{path.stem}.manifest.json"))
    episodes = _read_run_mc_summary(run)["episodes"]
    assert len(episodes) == 6
    assert all(row["completed"] is True and row["lap_time_s"] == 1.5 for row in episodes)


def test_pareto_shows_completion_and_unknown_counts(
    benchmark_run: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks.make_figures import _pareto

    _, stats, _, _ = benchmark_run
    stats[_VARIANTS[2]].update(
        comparison_seeds=2, completed_episodes=1, completion_unknown_seeds=[89]
    )
    episodes = [
        {"variant": variant, "seed": 77, "lap_time_s": value}
        for variant, value in ((_VARIANTS[1], 10.0), (_VARIANTS[2], 11.0))
    ]
    fig = _pareto({"variants": stats}, episodes)
    labels = " ".join(text.get_text() for text in fig.axes[0].texts)
    assert "1/2 completed" in labels
    assert "1 unknown" in labels
