import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binomtest, wilcoxon

pytestmark = pytest.mark.bench


@pytest.fixture(autouse=True)
def _benchmark_import_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))


@pytest.mark.parametrize(("k", "n", "alpha"), [(0, 299, 0.05), (7, 23, 0.1), (12, 12, 0.05)])
def test_clopper_pearson_matches_scipy(k: int, n: int, alpha: float) -> None:
    from benchmarks.stats import clopper_pearson

    exact = binomtest(k, n).proportion_ci(confidence_level=1 - alpha)
    assert clopper_pearson(k, n, alpha) == pytest.approx(exact, abs=1e-9, rel=0)


def test_zero_violations_headline_uses_one_sided_bound() -> None:
    from benchmarks.stats import clopper_pearson

    interval = clopper_pearson(0, 299, alternative="less")
    assert interval[1] < 0.01
    exact = binomtest(0, 299, alternative="less").proportion_ci()
    assert interval == pytest.approx(exact, abs=1e-9, rel=0)


def test_mcnemar_uses_only_discordant_pairs() -> None:
    from benchmarks.stats import mcnemar_exact

    a = [True, True, True, True, False, True, False]
    b = [False, False, False, False, True, True, False]
    assert mcnemar_exact(a, b) == pytest.approx(binomtest(4, 5).pvalue)
    assert mcnemar_exact(a, a) == 1


def test_wilcoxon_matches_scipy() -> None:
    from benchmarks.stats import wilcoxon_paired

    a = [13, 12, 6, 8, 15]
    b = [12, 10, 9, 12, 10]
    assert wilcoxon_paired(a, b) == pytest.approx(wilcoxon(a, b).pvalue)
    assert wilcoxon_paired(a, a) == 1


def test_holm_caps_and_restores_input_order() -> None:
    from benchmarks.stats import holm

    assert holm([0.03, 0.01, 0.025, 0.8]) == pytest.approx([0.075, 0.04, 0.075, 0.8])


def test_bootstrap_seed_controls_resampling() -> None:
    from benchmarks.stats import bootstrap_ci

    data = [1, 2, 20, 40]
    # With one replicate both percentiles must equal the sampled statistic.
    sample = np.random.default_rng(42).choice(data, size=len(data), replace=True)
    expected = (np.mean(sample),) * 2
    assert bootstrap_ci(data, np.mean, n=1, seed=42) == pytest.approx(expected)
    assert bootstrap_ci(data, np.mean, n=1, seed=42) == bootstrap_ci(data, np.mean, n=1, seed=42)


def test_compare_pairs_by_seed_and_retains_failed_and_missing_episodes(tmp_path: Path) -> None:
    import pandas as pd
    from benchmarks.stats import compare

    reference = "B2_nominal_psf"
    frame = pd.DataFrame(
        [
            (reference, 10, False, 8),
            (reference, 20, True, 12),
            (reference, 30, False, 15),
            (reference, 40, False, 10),
            ("other", 40, False, 11),
            ("other", 20, False, 15),
            ("other", 10, False, np.nan),
        ],
        columns=["variant", "seed", "violated", "lap_time_s"],
    )
    frame.to_parquet(tmp_path / "episodes.parquet", index=False)
    result = compare(tmp_path)
    assert result == compare(frame)
    assert result["variants"]["other"]["failed_seeds"] == [10, 30]
    assert result["variants"]["other"]["adverse_episodes"] == 2
    assert result["variants"]["other"]["violating_episodes"] == 0
    comparison = result["comparisons"]["other"]
    assert comparison["n_pairs"] == 4
    assert comparison["n_lap_time_pairs"] == 2
    assert comparison["median_lap_time_delta_s"] == 2
    assert comparison["median_lap_time_loss_pct"] == pytest.approx(17.5)
    assert comparison["variant_only_adverse"] == 2
    assert comparison["reference_only_adverse"] == 1

    script = Path(__file__).resolve().parents[2] / "benchmarks" / "stats.py"
    subprocess.run([sys.executable, str(script), str(tmp_path)], check=True)
    assert json.loads((tmp_path / "stats.json").read_text()) == result


def test_compare_reports_completion_rate_for_all_known_episodes() -> None:
    import pandas as pd
    from benchmarks.stats import compare

    frame = pd.DataFrame(
        [
            ("reference", 1, False, True, 10.0),
            ("reference", 2, False, False, None),
        ],
        columns=["variant", "seed", "violated", "completed", "lap_time_s"],
    )
    report = compare(frame, reference="reference")["variants"]["reference"]
    assert report["completed_episodes"] == 1
    assert report["completion_unknown_seeds"] == []
    assert report["completion_rate"] == pytest.approx(0.5)
    assert report["failed_seeds"] == [2]


@pytest.mark.parametrize("value", [True, "1.0"])
def test_compare_rejects_non_numeric_finish_time(value: object) -> None:
    import pandas as pd
    from benchmarks.stats import compare

    frame = pd.DataFrame(
        [("reference", 1, False, True, value)],
        columns=["variant", "seed", "violated", "completed", "lap_time_s"],
    )
    with pytest.raises(ValueError, match="lap time"):
        compare(frame, reference="reference")


def test_compare_pairs_normalized_intervention_cost_by_seed() -> None:
    import pandas as pd
    from benchmarks.stats import compare

    frame = pd.DataFrame(
        [
            ("reference", 1, False, 0.1),
            ("reference", 2, False, 0.2),
            ("other", 2, False, 0.5),
            ("other", 1, False, 0.2),
            ("other", 3, False, None),
        ],
        columns=["variant", "seed", "violated", "intervention_cost_normalized_s"],
    )
    comparison = compare(frame, reference="reference")["comparisons"]["other"]
    assert comparison["n_intervention_cost_pairs"] == 2
    assert comparison["median_intervention_cost_delta_s"] == pytest.approx(0.2)


@pytest.mark.parametrize("value", [True, -0.1, float("inf")])
def test_compare_rejects_invalid_intervention_cost(value: object) -> None:
    import pandas as pd
    from benchmarks.stats import compare

    frame = pd.DataFrame(
        [("reference", 1, False, value)],
        columns=["variant", "seed", "violated", "intervention_cost_normalized_s"],
    )
    with pytest.raises(ValueError, match="intervention cost"):
        compare(frame, reference="reference")


def test_compare_reads_current_summary_and_resolves_seeds_from_manifests(tmp_path: Path) -> None:
    from benchmarks.stats import compare

    episodes = []
    for variant, seeds in (("reference", [10, 20]), ("other", [20, 10])):
        (tmp_path / variant).mkdir()
        for i, seed in enumerate(seeds):
            episode = f"episode_{i:04d}"
            episodes.append({"variant": variant, "episode": episode, "violated": seed == 20})
            (tmp_path / variant / f"{episode}.manifest.json").write_text(
                json.dumps({"seeds": {"episode": seed}})
            )
    (tmp_path / "summary.json").write_text(json.dumps({"episodes": episodes}))

    comparison = compare(tmp_path, reference="reference")["comparisons"]["other"]
    assert comparison["n_pairs"] == 2
    assert comparison["mcnemar_pvalue"] == 1
    assert comparison["n_lap_time_pairs"] == 0
    assert comparison["wilcoxon_pvalue"] is None


def test_compare_prefers_summary_json_to_stale_episodes_parquet(tmp_path: Path) -> None:
    import pandas as pd
    from benchmarks.stats import compare

    pd.DataFrame([{"variant": "reference", "seed": 1, "violated": True}]).to_parquet(
        tmp_path / "episodes.parquet", index=False
    )
    (tmp_path / "summary.json").write_text(
        json.dumps({"episodes": [{"variant": "reference", "seed": 1, "violated": False}]}),
        encoding="utf-8",
    )

    result = compare(tmp_path, reference="reference")
    assert result["variants"]["reference"]["violating_episodes"] == 0


@pytest.mark.parametrize("cache", ["summary", "parquet"])
def test_compare_preserves_planned_seeds_after_summarizing(tmp_path: Path, cache: str) -> None:
    import pandas as pd
    from benchmarks.stats import compare
    from tests.unit.test_summarize_runs import _run, _write_episode

    reference = tmp_path / "B2_nominal_psf"
    reference.mkdir()
    (reference / "manifest.json").write_text(json.dumps({"seeds": {"episodes": [42, 43]}}))
    (reference / "episode_0000.manifest.json").write_text(json.dumps({"seeds": {"episode": 42}}))
    episode = reference / "episode_0000.parquet"
    _write_episode(episode, [False])
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    (interrupted / "manifest.json").write_text(json.dumps({"seeds": {"episodes": [42, 43]}}))

    before = compare(tmp_path)
    result = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    if cache == "parquet":
        parquet = tmp_path / "episodes.parquet"
        pd.DataFrame([{"variant": reference.name, "seed": 42, "violated": False}]).to_parquet(
            parquet, index=False
        )
        (tmp_path / "summary.json").unlink()
        episode.unlink()
        standalone = compare(parquet)
        assert standalone["variants"][reference.name]["missing_seeds"] == []
        assert set(standalone["variants"]) == {reference.name}
    after = compare(tmp_path)

    for report in (before, after):
        baseline = report["variants"][reference.name]
        assert baseline["observed_episodes"] == 1
        assert baseline["violating_episodes"] == 0
        assert baseline["missing_seeds"] == baseline["failed_seeds"] == [43]
        assert baseline["adverse_episodes"] == 1
        assert report["variants"]["interrupted"]["missing_seeds"] == [42, 43]
    assert (
        before["variants"][reference.name]["adverse_ci95"]
        == after["variants"][reference.name]["adverse_ci95"]
    )
    assert (
        before["variants"][reference.name]["adverse_upper95"]
        == after["variants"][reference.name]["adverse_upper95"]
    )


def test_compare_reads_run_mc_logs_and_retains_unrecorded_seeds(tmp_path: Path) -> None:
    import pandas as pd
    from benchmarks.stats import compare

    for variant, outcomes in (
        ("reference", {10: [False, True, False], 20: [False]}),
        ("other", {10: [False]}),
        ("interrupted", {}),
    ):
        folder = tmp_path / variant
        folder.mkdir()
        seeds = [10, 20, 30]
        if variant != "other":
            (folder / "manifest.json").write_text(json.dumps({"seeds": {"episodes": seeds}}))
        if outcomes:
            (folder / "smoke_summary.json").write_text(json.dumps({"episodes": len(outcomes)}))
        for i, seed in enumerate(seeds):
            episode = f"episode_{i:04d}"
            manifest = json.dumps({"seeds": {"episode": seed}})
            if seed in outcomes:
                steps = pd.DataFrame({"off_track": outcomes[seed]})
                steps.to_parquet(folder / f"{episode}.parquet")
                pd.DataFrame({"solve_time_s": [0.01]}).to_parquet(
                    folder / f"{episode}.timing.parquet"
                )
                (folder / f"{episode}.timing.manifest.json").write_text(manifest)
            if seed in outcomes or (variant == "other" and seed == 20):
                (folder / f"{episode}.manifest.json").write_text(manifest)

    report = compare(tmp_path, reference="reference")
    assert report["lap_times_available"] is False
    assert report["variants"]["reference"]["violating_episodes"] == 1
    assert report["variants"]["reference"]["failed_seeds"] == [30]
    assert report["variants"]["other"]["observed_episodes"] == 1
    assert report["variants"]["other"]["missing_seeds"] == [20, 30]
    assert report["variants"]["other"]["adverse_episodes"] == 2
    assert report["variants"]["interrupted"]["observed_episodes"] == 0
    assert report["variants"]["interrupted"]["failed_seeds"] == [10, 20, 30]
    assert report["variants"]["interrupted"]["adverse_episodes"] == 3
    assert report["comparisons"]["other"]["n_pairs"] == 3
    assert report["comparisons"]["other"]["reference_only_adverse"] == 1
