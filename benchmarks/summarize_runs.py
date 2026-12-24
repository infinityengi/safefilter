"""Summarize Monte Carlo racing episodes from their Parquet logs.

Progress averages episode-level rates. Intervention rates and solve-time percentiles pool
logged steps (including zero solve times). The optional plot uses the recorded track
identity only to reconstruct the reference curvature.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import beta

from safefilter.types import FloatArray

if __package__:
    from .episode_outcome import (
        EpisodeOutcome,
        read_episode_outcome,
        read_episode_seed,
        read_intervention_cost,
    )
    from .solver_status import SolverStatusCounts, count_solver_statuses, pool_solver_statuses
else:
    from episode_outcome import (
        EpisodeOutcome,
        read_episode_outcome,
        read_episode_seed,
        read_intervention_cost,
    )
    from solver_status import SolverStatusCounts, count_solver_statuses, pool_solver_statuses

# Racing Parquet has one row per 50 Hz driver step, not per 500 Hz plant step.
_STEP_S = 0.02


@dataclass(frozen=True)
class _Episode:
    path: Path
    violation_steps: int
    progress_m: float
    interventions: int
    solve_times: FloatArray
    violation_positions: FloatArray
    outcome: EpisodeOutcome | None
    intervention_cost_normalized_s: float | None
    solver_statuses: SolverStatusCounts

    @property
    def steps(self) -> int:
        return len(self.solve_times)


def _require_columns(table: pa.Table, path: Path, *columns: str) -> None:
    missing = set(columns).difference(table.column_names)
    if missing:
        raise ValueError(f"{path} must contain columns: {', '.join(sorted(missing))}")
    for name in columns:
        if table[name].null_count:
            raise ValueError(f"{path}: {name} must not contain nulls")


def _read_episode(path: Path, *, plot: bool) -> _Episode:
    data = pq.read_table(path)
    _require_columns(data, path, "off_track", "progress_m", "intervened")
    if not data.num_rows:
        raise ValueError(f"{path} must contain at least one step")
    for name in ("off_track", "intervened"):
        if not pa.types.is_boolean(data[name].type):
            raise ValueError(f"{path}: {name} must be boolean")

    timing_path = path.with_suffix(".timing.parquet")
    if "solve_time_s" in data.column_names:
        timing_path, timing = path, data
    else:
        if not timing_path.is_file():
            raise ValueError(f"{path} or its timing sidecar must contain solve_time_s")
        timing = pq.read_table(timing_path)
        _require_columns(data, path, "step")
        _require_columns(timing, timing_path, "step")
        if not data["step"].combine_chunks().equals(timing["step"].combine_chunks()):
            raise ValueError(f"{timing_path}: steps must match {path.name}")
    _require_columns(timing, timing_path, "solve_time_s")

    violations = data["off_track"].to_numpy()
    progress = np.asarray(data["progress_m"].to_numpy(), dtype=np.float64)
    solve_times = np.asarray(timing["solve_time_s"].to_numpy(), dtype=np.float64)
    if not np.isfinite(progress).all():
        raise ValueError(f"{path}: progress_m must be finite")
    if not np.isfinite(solve_times).all() or (solve_times < 0).any():
        raise ValueError(f"{timing_path}: solve_time_s must be finite and nonnegative")
    positions = np.empty(0)
    if plot:
        _require_columns(data, path, "s_m")
        positions = np.asarray(data["s_m"].to_numpy(), dtype=np.float64)[violations]
        if not np.isfinite(positions).all():
            raise ValueError(f"{path}: violation positions s_m must be finite")
    return _Episode(
        path,
        int(np.count_nonzero(violations)),
        float(progress.sum()),
        int(np.count_nonzero(data["intervened"].to_numpy())),
        solve_times,
        positions,
        read_episode_outcome(path),
        read_intervention_cost(path),
        count_solver_statuses(data, path),
    )


def _summarize(variant: str, episodes: list[_Episode]) -> dict[str, str | int | float | None]:
    n = len(episodes)
    k = sum(episode.violation_steps > 0 for episode in episodes)
    violation_steps = sum(episode.violation_steps for episode in episodes)
    solve_times = np.concatenate([episode.solve_times for episode in episodes])
    p50, p99 = np.percentile(solve_times, [50, 99])
    return {
        "variant": variant,
        "episodes": n,
        "violating_episodes": k,
        "episode_violation_rate": k / n,
        "ci95_low": float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
        "ci95_high": float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0,
        "violation_steps": violation_steps,
        "violation_duration_s": violation_steps * _STEP_S,
        "mean_progress_mps": sum(e.progress_m / (e.steps * _STEP_S) for e in episodes) / n,
        "intervention_rate": sum(e.interventions for e in episodes) / len(solve_times),
        "solve_time_p50_s": float(p50),
        "solve_time_p99_s": float(p99),
        **pool_solver_statuses(e.solver_statuses for e in episodes),
    }


def _plot_violations(run_dir: Path, variants: dict[str, list[_Episode]]) -> None:
    from matplotlib.figure import Figure

    from safefilter.models.track import Track

    sources = set()
    for episodes in variants.values():
        for episode in episodes:
            manifest = episode.path.with_suffix(".manifest.json")
            source = json.loads(manifest.read_text())["resolved_config"].get("track_source")
            if not isinstance(source, str) or not source:
                raise ValueError(f"{manifest} must identify the track_source for --plot")
            sources.add(source)
    if len(sources) != 1:
        raise ValueError("all episodes must use the same track_source for --plot")
    source = sources.pop()
    if source == "synthetic_circle":
        # Recreate the smoke-test reference track without importing gymnasium.
        angle = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
        track = Track(
            np.column_stack((50 * np.cos(angle), 50 * np.sin(angle), np.full((64, 2), 5)))
        )
    else:
        track = Track.from_csv(Path(source))

    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    for row, episodes in enumerate(variants.values()):
        s = np.concatenate([e.violation_positions for e in episodes]) % track.length_m
        ax.scatter(s, np.full(len(s), row), alpha=0.5, s=12)
    ax.set(yticks=range(len(variants)), yticklabels=list(variants), xlim=(0, track.length_m))
    ax.set(xlabel="Track arc length s (m)", ylabel="Off-track steps by variant")
    curvature = ax.twinx()
    s_grid = np.linspace(0, track.length_m, 1500)
    curvature.plot(s_grid, [track.curvature(float(s)) for s in s_grid], color="0.4", alpha=0.7)
    curvature.set_ylabel("Signed centerline curvature (1/m)")
    fig.savefig(run_dir / "violations_vs_s.png", dpi=150)


def main() -> None:
    """Write per-variant CSV and JSON summaries and print a per-variant table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory containing variant subdirectories")
    parser.add_argument("--plot", action="store_true", help="Plot violations along the track [viz]")
    args = parser.parse_args()
    run_dir: Path = args.run_dir

    variants: dict[str, list[_Episode]] = defaultdict(list)
    for path in sorted(run_dir.glob("*/episode_*.parquet")):
        if path.name.endswith(".timing.parquet"):
            episode_name = path.name.removesuffix(".timing.parquet") + ".parquet"
            if not path.with_name(episode_name).is_file():
                raise ValueError(f"{path} must have a matching episode Parquet file")
        else:
            variants[path.parent.name].append(_read_episode(path, plot=args.plot))
    if not variants:
        raise ValueError(
            f"{run_dir} must contain episode Parquet logs under variant subdirectories"
        )

    rows = [_summarize(variant, episodes) for variant, episodes in variants.items()]
    episode_rows = [
        {
            "variant": variant,
            "episode": episode.path.stem,
            "steps": episode.steps,
            "violated": bool(episode.violation_steps),
            "violation_steps": episode.violation_steps,
            "progress_m": episode.progress_m,
            **episode.solver_statuses,
        }
        for variant, episodes in variants.items()
        for episode in episodes
    ]
    for row, episode in zip(
        episode_rows,
        (episode for episodes in variants.values() for episode in episodes),
        strict=True,
    ):
        if (seed := read_episode_seed(episode.path)) is not None:
            row["seed"] = seed
        if episode.outcome is not None:
            row.update(episode.outcome)
        if episode.intervention_cost_normalized_s is not None:
            row["intervention_cost_normalized_s"] = episode.intervention_cost_normalized_s
    if args.plot:
        _plot_violations(run_dir, variants)
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (run_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump({"variants": rows, "episodes": episode_rows}, stream, indent=2, allow_nan=False)
        stream.write("\n")

    print("Observed episode violation rates (two-sided 95% Clopper-Pearson CI)")
    print(*rows[0], sep="\t")
    for row in rows:
        print(*(f"{v:.6g}" if isinstance(v, float) else v for v in row.values()), sep="\t")


if __name__ == "__main__":
    main()
