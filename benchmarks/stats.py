"""Compare paired benchmark episodes and report empirical statistics."""

import argparse
import json
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.typing import ArrayLike
from scipy.stats import beta, binomtest, wilcoxon

from safefilter.types import FloatArray

if __package__:
    from .episode_outcome import read_episode_outcome, read_episode_seed, read_intervention_cost
    from .solver_status import (
        SolverStatusCounts,
        SolverStatusSummary,
        count_solver_statuses,
        pool_solver_statuses,
    )
else:
    from episode_outcome import read_episode_outcome, read_episode_seed, read_intervention_cost
    from solver_status import (
        SolverStatusCounts,
        SolverStatusSummary,
        count_solver_statuses,
        pool_solver_statuses,
    )

_Interval = tuple[float, float]


def clopper_pearson(
    k: int,
    n: int,
    alpha: float = 0.05,
    *,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
) -> _Interval:
    """Return an exact binomial interval; ``less`` gives a one-sided upper bound."""
    if not isinstance(k, Integral) or not isinstance(n, Integral) or not 0 <= k <= n or n == 0:
        raise ValueError("counts must be integers with 0 <= k <= n and n > 0")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("alternative must be two-sided, less or greater")
    tail = alpha / 2 if alternative == "two-sided" else alpha
    low = float(beta.ppf(tail, k, n - k + 1)) if k and alternative != "less" else 0.0
    high = float(beta.isf(tail, k + 1, n - k)) if k < n and alternative != "greater" else 1.0
    return low, high


def _paired(a: ArrayLike, b: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(a), np.asarray(b)
    if x.ndim != 1 or x.shape != y.shape or not x.size:
        raise ValueError("samples must be nonempty paired vectors of equal length")
    return x, y


def mcnemar_exact(a: ArrayLike, b: ArrayLike) -> float:
    """Return the two-sided exact McNemar p-value for paired boolean outcomes."""
    x, y = _paired(a, b)
    if x.dtype.kind != "b" or y.dtype.kind != "b":
        raise ValueError("McNemar outcomes must be boolean")
    discordant = int(np.count_nonzero(x != y))
    return float(binomtest(int(np.count_nonzero(x & ~y)), discordant).pvalue) if discordant else 1.0


def wilcoxon_paired(a: ArrayLike, b: ArrayLike) -> float:
    """Return the two-sided signed-rank p-value for finite paired observations."""
    x, y = _paired(a, b)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Wilcoxon observations must be finite")
    return float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0


def bootstrap_ci(
    data: ArrayLike,
    stat: Callable[[FloatArray], float],
    n: int = 10_000,
    seed: int = 0,
    *,
    alpha: float = 0.05,
) -> _Interval:
    """Return the percentile bootstrap interval for a scalar sample statistic (e.g. p99)."""
    sample = np.asarray(data, dtype=np.float64)
    if sample.ndim != 1 or not sample.size or not np.isfinite(sample).all():
        raise ValueError("bootstrap data must be a nonempty finite vector")
    if not isinstance(n, Integral) or n < 1 or not 0 < alpha < 1:
        raise ValueError("n must be a positive integer and alpha must be between 0 and 1")
    rng = np.random.default_rng(seed)
    estimates = np.fromiter(
        (stat(rng.choice(sample, size=sample.size, replace=True)) for _ in range(n)),
        dtype=np.float64,
        count=n,
    )
    if not np.isfinite(estimates).all():
        raise ValueError("bootstrap statistic must return finite estimates")
    low, high = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def holm(pvalues: ArrayLike) -> list[float]:
    """Return Holm-adjusted p-values in input order."""
    values = np.asarray(pvalues, dtype=np.float64)
    if values.ndim != 1 or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("p-values must be a vector of values in [0, 1]")
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    )
    return adjusted.tolist()


@dataclass(frozen=True)
class _Episode:
    violated: bool
    lap_time_s: float | None
    completed: bool | None
    termination: str | None
    intervention_cost_normalized_s: float | None
    solver_statuses: SolverStatusCounts


class _VariantStats(SolverStatusSummary):
    comparison_seeds: int
    observed_episodes: int
    violating_episodes: int
    violation_ci95: list[float]
    violation_upper95: float
    failed_seeds: list[int]
    missing_seeds: list[int]
    adverse_episodes: int
    adverse_ci95: list[float]
    adverse_upper95: float
    completed_episodes: int
    completion_unknown_seeds: list[int]
    completion_rate: float | None
    completion_rate_lower_bound: float
    termination_counts: dict[str, int]


class _Comparison(TypedDict):
    n_pairs: int
    variant_only_adverse: int
    reference_only_adverse: int
    n_lap_time_pairs: int
    median_lap_time_delta_s: float | None
    median_lap_time_delta_ci95_s: list[float] | None
    median_lap_time_loss_pct: float | None
    n_intervention_cost_pairs: int
    median_intervention_cost_delta_s: float | None
    mcnemar_pvalue: float
    mcnemar_pvalue_holm: float
    wilcoxon_pvalue: float | None
    wilcoxon_pvalue_holm: float | None


class _Report(TypedDict):
    reference: str
    lap_times_available: bool
    variants: dict[str, _VariantStats]
    comparisons: dict[str, _Comparison]


def _read_summary(source: Path) -> pd.DataFrame:
    """Read an explicit Parquet file or prefer the run directory's summary."""
    if source.is_file():
        return pd.read_parquet(source)
    summary = source / "summary.json"
    if not summary.is_file():
        parquet = source / "episodes.parquet"
        if parquet.is_file():
            return pd.read_parquet(parquet)
        return _read_run_mc(source)
    with summary.open(encoding="utf-8") as stream:
        rows = json.load(stream)["episodes"]
    if not rows:
        return pd.DataFrame(columns=["variant", "seed", "violated"])
    for row in rows:
        if "seed" not in row:
            log = source / row["variant"] / f"{row['episode']}.parquet"
            row["seed"] = _require_episode_seed(log)
    return pd.DataFrame.from_records(rows)


def _require_episode_seed(log: Path) -> int:
    seed = read_episode_seed(log)
    if seed is None:
        raise ValueError(f"{log.with_suffix('.manifest.json')}: missing recorded episode seed")
    return seed


def _read_run_mc(source: Path) -> pd.DataFrame:
    rows = []
    for folder in sorted(path for path in source.iterdir() if path.is_dir()):
        logs = {
            path
            for path in folder.glob("episode_*.parquet")
            if not path.name.endswith(".timing.parquet")
        }
        sidecars = {
            path.with_name(path.name.removesuffix(".manifest.json") + ".parquet")
            for path in folder.glob("episode_*.manifest.json")
            if not path.name.endswith(".timing.manifest.json")
        }
        for log in sorted(logs | sidecars):
            seed = _require_episode_seed(log)
            violated = None
            row = {"variant": folder.name, "seed": seed}
            if log in logs:
                parquet = pq.ParquetFile(log)
                columns = ["off_track"]
                if "solver_status" in parquet.schema_arrow.names:
                    columns.append("solver_status")
                data = parquet.read(columns=columns)
                off_track = data["off_track"]
                if off_track.null_count:
                    raise ValueError(f"{log}: off_track must not contain nulls")
                if len(off_track):
                    violated = bool(off_track.to_numpy().any())
                    row.update(count_solver_statuses(data, log))
            row["violated"] = violated
            if violated is not None:
                outcome = read_episode_outcome(log)
                if outcome is not None:
                    row.update(outcome)
                cost = read_intervention_cost(log)
                if cost is not None:
                    row["intervention_cost_normalized_s"] = cost
            rows.append(row)

    if rows:
        return pd.DataFrame.from_records(rows)
    return pd.DataFrame(columns=["variant", "seed", "violated"])


def _read_status_counts(row: dict) -> SolverStatusCounts:
    def count(key: str) -> int:
        value = row.get(key)
        if pd.isna(value):
            return 0
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value < 0
            or int(value) != value
        ):
            raise ValueError(f"{key} must be a nonnegative integer")
        return int(value)

    steps = count("solver_status_steps")
    hard = count("hard_infeasible_steps")
    other = count("other_nonzero_status_steps")
    if hard + other > steps:
        raise ValueError("nonzero solver statuses cannot exceed the recorded step count")
    return SolverStatusCounts(
        solver_status_steps=steps, hard_infeasible_steps=hard, other_nonzero_status_steps=other
    )


def _index_episodes(frame: pd.DataFrame) -> dict[str, dict[int, _Episode | None]]:
    required = {"variant", "seed", "violated"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"episode summary must contain {', '.join(sorted(missing))}")
    variants: dict[str, dict[int, _Episode | None]] = {}
    for row in frame.to_dict(orient="records"):
        variant, seed, violated = row["variant"], row["seed"], row["violated"]
        if not isinstance(variant, str) or not variant:
            raise ValueError("variant must be a nonempty name")
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError(f"{variant}: seed must be an integer")
        if violated is not None and not isinstance(violated, (bool, np.bool_)):
            raise ValueError(f"{variant} seed {seed}: violated must be boolean or null")
        episodes = variants.setdefault(variant, {})
        if seed in episodes:
            raise ValueError(f"{variant}: seed {seed} must occur only once")
        value = row.get("lap_time_s")
        if value is None or value is pd.NA:
            lap_time = None
        elif isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{variant} seed {seed}: lap time must be numeric or null")
        else:
            lap_time = None if math.isnan(value) else float(value)
        if lap_time is not None and (not math.isfinite(lap_time) or lap_time <= 0):
            raise ValueError(f"{variant} seed {seed}: lap time must be positive and finite or null")
        completion = row.get("completed")
        if pd.isna(completion):
            completion = None
        elif not isinstance(completion, (bool, np.bool_)):
            raise ValueError(f"{variant} seed {seed}: completed must be boolean or null")
        else:
            completion = bool(completion)
        if completion is not None and completion != (lap_time is not None):
            raise ValueError(f"{variant} seed {seed}: completion and lap time must agree")
        if "completed" in frame.columns and completion is None and lap_time is not None:
            raise ValueError(f"{variant} seed {seed}: lap time requires known completion")
        termination = row.get("termination")
        if termination is None or (isinstance(termination, float) and math.isnan(termination)):
            termination = None
        elif (
            not isinstance(termination, str)
            or termination not in {"completed", "terminated", "truncated", "step_limit"}
            or completion is None
            or (termination == "completed") != completion
        ):
            raise ValueError(f"{variant} seed {seed}: invalid termination category")
        value = row.get("intervention_cost_normalized_s")
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{variant} seed {seed}: intervention cost must be numeric")
        cost = None if pd.isna(value) else float(value)
        if cost is not None and (not math.isfinite(cost) or cost < 0):
            raise ValueError(f"{variant} seed {seed}: intervention cost must be finite and >= 0")
        episodes[int(seed)] = (
            None
            if violated is None
            else _Episode(
                bool(violated), lap_time, completion, termination, cost, _read_status_counts(row)
            )
        )
    return variants


def compare(run_dir: str | Path | pd.DataFrame, reference: str = "B2_nominal_psf") -> _Report:
    """Compare episode rows from a DataFrame, Parquet file, or run directory.

    A directory supplies ``episodes.parquet``, ``summary.json`` with episode
    manifests, or per-variant run_mc logs and manifests. Rows use ``variant``,
    ``seed``, ``violated`` (null for an unobserved episode), and optional
    ``lap_time_s`` and ``completed``. Variant manifests supply planned seeds
    even when reading cached rows, and sidecar-only seeds remain unobserved.
    Missing episodes and recorded nonfinishers count as failures; unknown
    completion is not inferred as a timeout. Legacy
    tables with lap times but no completion column treat null times as failures.
    McNemar tests violation-or-failure across the union of seeds;
    lap-time statistics (including percentage loss relative to the reference)
    are conditional on both runs having a measured time; violations are reported
    separately. Times represent all configured laps, at the end of the finishing
    20 ms driver step, not interpolated crossing times.
    Violation intervals describe recorded labels only (the full unit interval
    when none are recorded); adverse intervals also account for failures.
    The hard-infeasibility rate pools only steps with recorded solver status.
    Holm adjusts all available paired tests in the report as one family.
    """
    frame = run_dir if isinstance(run_dir, pd.DataFrame) else _read_summary(Path(run_dir))
    indexed = _index_episodes(frame)
    if not isinstance(run_dir, pd.DataFrame) and Path(run_dir).is_dir():
        planned = []
        for manifest in sorted(Path(run_dir).glob("*/manifest.json")):
            with manifest.open(encoding="utf-8") as stream:
                seeds = json.load(stream)["seeds"].get("episodes", [])
            planned.extend(
                {"variant": manifest.parent.name, "seed": seed, "violated": None} for seed in seeds
            )
        for manifest in sorted(Path(run_dir).glob("*/episode_*.manifest.json")):
            if manifest.name.endswith(".timing.manifest.json"):
                continue
            log = manifest.with_name(manifest.name.removesuffix(".manifest.json") + ".parquet")
            if not log.is_file():
                seed = _require_episode_seed(log)
                indexed.setdefault(manifest.parent.name, {}).setdefault(seed, None)
        if planned:
            for variant, episodes in _index_episodes(pd.DataFrame.from_records(planned)).items():
                existing = indexed.setdefault(variant, {})
                for seed in episodes:
                    existing.setdefault(seed, None)
    if reference not in indexed:
        raise ValueError(f"episode summary must contain reference variant {reference!r}")
    seeds = sorted({seed for episodes in indexed.values() for seed in episodes})
    variants = {
        variant: {seed: episode for seed, episode in episodes.items() if episode is not None}
        for variant, episodes in indexed.items()
    }
    lap_times_available = "lap_time_s" in frame.columns
    completion_available = "completed" in frame.columns
    report: _Report = {
        "reference": reference,
        "lap_times_available": lap_times_available,
        "variants": {},
        "comparisons": {},
    }
    adverse: dict[str, list[bool]] = {}
    for variant, episodes in sorted(variants.items()):
        missing = [seed for seed in seeds if seed not in episodes]
        failed = sorted(
            missing
            + [
                seed
                for seed, e in episodes.items()
                if e.completed is False
                or (not completion_available and lap_times_available and e.lap_time_s is None)
            ]
        )
        unknown = [
            seed for seed in seeds if seed not in episodes or episodes[seed].completed is None
        ]
        completed_count = sum(e.completed is True for e in episodes.values())
        violations = {seed for seed, e in episodes.items() if e.violated}
        adverse_seeds = violations.union(failed)
        adverse[variant] = [seed in adverse_seeds for seed in seeds]
        n_violations, n_observed, n_adverse = len(violations), len(episodes), len(adverse_seeds)
        report["variants"][variant] = {
            "comparison_seeds": len(seeds),
            "observed_episodes": n_observed,
            "violating_episodes": n_violations,
            "violation_ci95": (
                list(clopper_pearson(n_violations, n_observed)) if n_observed else [0.0, 1.0]
            ),
            "violation_upper95": (
                clopper_pearson(n_violations, n_observed, alternative="less")[1]
                if n_observed
                else 1.0
            ),
            "failed_seeds": failed,
            "missing_seeds": missing,
            "adverse_episodes": n_adverse,
            "adverse_ci95": list(clopper_pearson(n_adverse, len(seeds))),
            "adverse_upper95": clopper_pearson(n_adverse, len(seeds), alternative="less")[1],
            "completed_episodes": completed_count,
            "completion_unknown_seeds": unknown,
            "completion_rate": completed_count / len(seeds) if not unknown else None,
            "completion_rate_lower_bound": completed_count / len(seeds),
            "termination_counts": dict(
                sorted(Counter(e.termination for e in episodes.values() if e.termination).items())
            ),
            **pool_solver_statuses(e.solver_statuses for e in episodes.values()),
        }

    pvalues: list[float] = []
    tests: list[tuple[_Comparison, Literal["mcnemar_pvalue_holm", "wilcoxon_pvalue_holm"]]] = []
    baseline = variants[reference]
    for variant, episodes in sorted(variants.items()):
        if variant == reference:
            continue
        x, y = [], []
        for seed in sorted(episodes.keys() & baseline.keys()):
            a, b = episodes[seed].lap_time_s, baseline[seed].lap_time_s
            if a is not None and b is not None:
                x.append(a)
                y.append(b)
        cost_deltas = []
        for seed in sorted(episodes.keys() & baseline.keys()):
            a = episodes[seed].intervention_cost_normalized_s
            b = baseline[seed].intervention_cost_normalized_s
            if a is not None and b is not None:
                cost_deltas.append(a - b)
        paired = list(zip(adverse[variant], adverse[reference], strict=True))
        p_mcnemar = mcnemar_exact(adverse[variant], adverse[reference])
        p_wilcoxon = wilcoxon_paired(x, y) if x else None
        deltas = np.asarray(x) - np.asarray(y)
        losses = 100 * (np.asarray(x) / np.asarray(y) - 1) if x else np.array([])
        comparison: _Comparison = {
            "n_pairs": len(seeds),
            "variant_only_adverse": sum(a and not b for a, b in paired),
            "reference_only_adverse": sum(b and not a for a, b in paired),
            "n_lap_time_pairs": len(x),
            "median_lap_time_delta_s": float(np.median(deltas)) if x else None,
            "median_lap_time_delta_ci95_s": list(bootstrap_ci(deltas, np.median)) if x else None,
            "median_lap_time_loss_pct": float(np.median(losses)) if x else None,
            "n_intervention_cost_pairs": len(cost_deltas),
            "median_intervention_cost_delta_s": (
                float(np.median(cost_deltas)) if cost_deltas else None
            ),
            "mcnemar_pvalue": p_mcnemar,
            "mcnemar_pvalue_holm": p_mcnemar,
            "wilcoxon_pvalue": p_wilcoxon,
            "wilcoxon_pvalue_holm": None,
        }
        report["comparisons"][variant] = comparison
        tests.append((comparison, "mcnemar_pvalue_holm"))
        pvalues.append(p_mcnemar)
        if p_wilcoxon is not None:
            tests.append((comparison, "wilcoxon_pvalue_holm"))
            pvalues.append(p_wilcoxon)
    for (comparison, key), pvalue in zip(tests, holm(pvalues), strict=True):
        comparison[key] = pvalue
    return report


def main() -> None:
    """Write stats.json next to the input summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Run directory or episode Parquet summary")
    parser.add_argument("--reference", default="B2_nominal_psf", help="Reference variant")
    args = parser.parse_args()
    source: Path = args.run_dir
    report = compare(source, reference=args.reference)
    output = source.parent if source.is_file() else source
    (output / "stats.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
