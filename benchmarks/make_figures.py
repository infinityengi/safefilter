"""Render §16.2 figures and a Markdown table from benchmark artifacts.

Run summarize_runs.py and stats.py first. Optional measured fields on the episode
summary rows (or episodes.parquet) are seed, lap_time_s and friction_mu. Additional
measurements, when collected, go in figure_summary.json:

* ablations: rows of variant, regime, violation_rate (fraction), max_excursion_m.
* reliability: rows of nominal and empirical coverage (fractions), optionally series.
* lap: one showcase trace with time_s, certainty, margin_m, wet_patch (two times),
  proposed_steer_rad, filtered_steer_rad, proposed_throttle, filtered_throttle,
  and margins_m (source name -> series).
* timing_stages_s: variant -> stage name -> mean duration in seconds.
* nav: rviz_image (path relative to the run), and trials (rows of variant,
  min_obstacle_distance_m, solve_time_s).

Missing evidence is labeled, never replaced with simulated or estimated results.
When only solve and total times were logged, timing uses the measured solve and
remaining filter time rather than inventing individual stage durations.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from matplotlib import style
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.ticker import PercentFormatter

from safefilter.models.track import Track

if __package__:
    from .episode_outcome import read_episode_outcome
    from .stats import bootstrap_ci
else:
    from episode_outcome import read_episode_outcome
    from stats import bootstrap_ci

_STYLE = Path(__file__).resolve().parents[1] / "safefilter_style.mplstyle"
_ORACLE = "B4_oracle_mpc"
_UNFILTERED = "B0_no_filter"
_FILTERED = "M_full_quad"
_DEADLINES_MS = (10, 20)  # Reference lines required by §16.2, not results.
_Row = dict[str, Any]


def _read_json(path: Path) -> _Row:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _figure(title: str, panels: int = 1) -> tuple[Figure, list[Axes]]:
    fig = Figure(figsize=(8, 2.8 * panels + 1), layout="constrained")
    fig.suptitle(title)
    return fig, list(fig.subplots(panels, 1, squeeze=False)[:, 0])


def _missing(ax: Axes, evidence: str) -> None:
    ax.text(0.5, 0.5, f"No recorded {evidence}", transform=ax.transAxes, ha="center", va="center")
    ax.set_axis_off()


def _xy(track: Track, s_m: np.ndarray, n_m: np.ndarray) -> np.ndarray:
    return np.array(
        [
            track.frenet_to_cartesian(float(s), float(n), 0.0)[:2]
            for s, n in zip(s_m, n_m, strict=True)
        ]
    ).T


def _track_trace(run: Path, paths: dict[str, dict[int, Path]]) -> Figure:
    fig, (ax,) = _figure("Paired track traces and vehicle-clearance tube")
    unfiltered, filtered = paths.get(_UNFILTERED, {}), paths.get(_FILTERED, {})
    for seed in sorted(unfiltered.keys() & filtered.keys()):
        pair = (unfiltered[seed], filtered[seed])
        a, b = [_read_json(p.with_suffix(".manifest.json"))["resolved_config"] for p in pair]
        source = a["track_source"]
        width = a["env"]["vehicle_width_m"]
        if (
            source != b["track_source"]
            or width != b["env"]["vehicle_width_m"]
            or a.get("policy") != b.get("policy")
        ):
            continue
        if source == "synthetic_circle":
            angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
            track = Track(
                np.column_stack((50 * np.cos(angle), 50 * np.sin(angle), np.full((64, 2), 5.0)))
            )
        else:
            csv = Path(source)
            track = Track.from_csv(csv if csv.is_file() else run / csv)
        s = np.linspace(0, track.length_m, 1024, endpoint=False)
        right, left = np.array([track.widths(float(pos)) for pos in s]).T
        edges = (_xy(track, s, width / 2 - right), _xy(track, s, left - width / 2))
        if np.any(right + left <= width):
            raise ValueError(f"{source}: track must be wider than the vehicle")
        shock = a.get("experiment", {}).get("shock") or {}
        center = shock.get("apex_s_m")
        if center is None:
            center = s[np.argmax([abs(track.curvature(float(pos))) for pos in s])]
        center_x, center_y, _ = track.frenet_to_cartesian(float(center), 0.0, 0.0)
        radius = float(np.sum(track.widths(float(center))))
        inset = ax.inset_axes([0.66, 0.57, 0.34, 0.43])
        traces = []
        for path in pair:
            data = pq.read_table(path, columns=["s_m", "n_m"])
            traces.append(_xy(track, data["s_m"].to_numpy(), data["n_m"].to_numpy()))
        # Fill the closed ribbon in strips so the interior is not shaded.
        inner, outer = (edge.T for edge in edges)
        tube = np.stack(
            (inner, np.roll(inner, -1, axis=0), np.roll(outer, -1, axis=0), outer), axis=1
        )
        for panel in (ax, inset):
            panel.add_collection(PolyCollection(tube, facecolors="0.88", edgecolors="none"))
            panel.autoscale_view()
            for xy, label, color, line in zip(
                traces, ("Unfiltered", "Filtered"), ("#D55E00", "#0072B2"), ("--", "-"), strict=True
            ):
                panel.plot(*xy, line, color=color, label=label)
            panel.set_aspect("equal", adjustable="box")
        ax.set(xlabel="x (m)", ylabel="y (m)", title=f"Seed {seed}")
        ax.legend()
        inset.set(
            xlim=(center_x - radius, center_x + radius),
            ylim=(center_y - radius, center_y + radius),
            xticks=[],
            yticks=[],
            title="Hairpin" if shock.get("apex_s_m") is not None else "Tightest corner",
        )
        ax.indicate_inset_zoom(inset, edgecolor="0.35")
        return fig
    _missing(ax, "paired unfiltered and filtered track traces")
    return fig


def _pareto(stats: _Row, episodes: list[_Row]) -> Figure:
    fig, (ax,) = _figure("Lap-time loss vs. observed episode violations")
    laps: dict[str, dict[int, float]] = defaultdict(dict)
    for row in episodes:
        if row.get("lap_time_s") is not None and row.get("seed") is not None:
            duration = row["lap_time_s"]
            if not np.isfinite(duration) or duration <= 0:
                raise ValueError("recorded lap_time_s must be finite and positive")
            variant_laps = laps[row["variant"]]
            if row["seed"] in variant_laps:
                raise ValueError(f"{row['variant']}: duplicate lap time for seed {row['seed']}")
            variant_laps[row["seed"]] = duration
    oracle = laps[_ORACLE]
    without_laps = []
    rng = np.random.default_rng(0)
    for variant, values in sorted(stats["variants"].items()):
        label = variant
        if "comparison_seeds" in values:
            label += (
                f"\n{values['completed_episodes']}/{values['comparison_seeds']} completed, "
                f"{len(values['completion_unknown_seeds'])} unknown"
            )
        observed, violations = values["observed_episodes"], values["violating_episodes"]
        rate = violations / observed if observed else None
        paired = laps[variant]
        seeds = sorted(oracle.keys() & paired.keys())
        if not seeds or rate is None:
            without_laps.append(f"{label}: {rate:.2%}" if rate is not None else f"{label}: N/A")
            continue
        losses = np.array([paired[s] / oracle[s] - 1 for s in seeds])
        loss = float(np.median(losses))
        lo, hi = bootstrap_ci(losses, np.median)
        resampled = rng.binomial(observed, rate, size=10_000) / observed
        bottom, top = np.quantile(resampled, [0.025, 0.975])
        point = ax.scatter(loss, rate)
        color = point.get_facecolor()[0]
        ax.hlines(rate, lo, hi, color=color)
        ax.vlines(loss, bottom, top, color=color)
        ax.annotate(label, (loss, rate), xytext=(4, 4), textcoords="offset points", fontsize=7)
    if without_laps:
        ax.text(
            1.02,
            1,
            "Not plottable (violation rate)\n" + "\n".join(without_laps),
            transform=ax.transAxes,
            va="top",
            fontsize=7,
        )
    ax.set(
        xlabel="Median paired lap-time loss vs. oracle (completed pairs only)",
        ylabel="Observed episode violation rate",
        title="95% percentile bootstrap intervals",
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    return fig


def _ablation(rows: list[_Row]) -> Figure:
    regimes = ("Nominal", "60 ms latency", "Low friction + GNSS tunnel")
    fig, axes = _figure("Tightening ablations by regime", 2)
    for ax, field, title in zip(
        axes,
        ("violation_rate", "max_excursion_m"),
        ("Violation rate", "Max excursion (m)"),
        strict=True,
    ):
        ax.set_title(title)
        if not rows:
            _missing(ax, "ablation measurements")
            continue
        variants = sorted({row["variant"] for row in rows})
        cells = {(row["variant"], row["regime"]): row[field] for row in rows}
        if len(cells) != len(rows) or any(r not in regimes for _, r in cells):
            raise ValueError("ablation rows must have unique variant/known regime pairs")
        matrix = np.array([[cells.get((v, r), np.nan) for r in regimes] for v in variants])
        image = ax.imshow(matrix, aspect="auto", cmap="cividis")
        ax.grid(False)
        ax.set_xticks(range(len(regimes)), regimes)
        ax.set_yticks(range(len(variants)), variants)
        bar = fig.colorbar(image, ax=ax)
        if field == "violation_rate":
            bar.ax.yaxis.set_major_formatter(PercentFormatter(1))
    return fig


def _line_panel(ax: Axes, lap: _Row, fields: dict[str, str], ylabel: str) -> None:
    if not all(name in lap for name in (*fields, "time_s")):
        _missing(ax, ylabel.lower() + " trace")
        return
    for name, label in fields.items():
        ax.plot(lap["time_s"], lap[name], label=label)
    ax.set(xlabel="Time (s)", ylabel=ylabel)
    if len(fields) > 1:
        ax.legend()


def _calibration(rows: list[_Row], lap: _Row) -> Figure:
    fig, (reliability, certainty, margin) = _figure("Ensemble calibration and wet patch", 3)
    if rows:
        reliability.plot([0, 1], [0, 1], "--", color="0.45", label="Ideal")
        for name in sorted({r.get("series", "Joint") for r in rows}):
            series = sorted(
                (r for r in rows if r.get("series", "Joint") == name), key=lambda r: r["nominal"]
            )
            reliability.plot(
                [r["nominal"] for r in series], [r["empirical"] for r in series], "o-", label=name
            )
        reliability.set(xlabel="Nominal coverage", ylabel="Empirical coverage")
        reliability.xaxis.set_major_formatter(PercentFormatter(1))
        reliability.yaxis.set_major_formatter(PercentFormatter(1))
        reliability.legend()
    else:
        _missing(reliability, "reliability curve")
    _line_panel(certainty, lap, {"certainty": "Certainty"}, "Certainty")
    _line_panel(margin, lap, {"margin_m": "Margin"}, "Effective margin (m)")
    for ax in (certainty, margin):
        if ax.axison and "wet_patch" in lap:
            ax.axvspan(*lap["wet_patch"], color="0.85", zorder=0, label="Wet patch")
            ax.legend()
    return fig


def _timing(
    samples: dict[str, list[np.ndarray]],
    breakdown: dict[str, dict[str, float]],
) -> tuple[Figure, Figure]:
    fig, (stages, cdf) = _figure("Filter timing", 2)
    supplement, (hist,) = _figure("Solve-time distribution")
    if breakdown:
        variants = sorted(breakdown)
        left = np.zeros(len(variants))
        for stage in sorted({s for row in breakdown.values() for s in row}):
            widths = np.array([breakdown[v].get(stage, np.nan) for v in variants]) * 1000
            present = np.isfinite(widths)
            stages.barh(
                np.asarray(variants)[present], widths[present], left=left[present], label=stage
            )
            left[present] += widths[present]
        stages.set_xlabel("Mean stage time (ms)")
        stages.legend()
    else:
        _missing(stages, "per-stage timing breakdown")
    if not samples:
        _missing(cdf, "solve times")
        _missing(hist, "solve times")
        return fig, supplement
    histogram_variant = _FILTERED if _FILTERED in samples else sorted(samples)[0]
    for variant, chunks in sorted(samples.items()):
        data = np.sort(np.concatenate(chunks) * 1000)
        p50, p99 = np.percentile(data, [50, 99])
        label = f"{variant} (p50 {p50:.3g}, p99 {p99:.3g} ms)"
        (line,) = cdf.step(
            np.r_[data[0], data], np.arange(data.size + 1) / data.size, where="post", label=label
        )
        if variant == histogram_variant:
            hist.hist(data, bins=40, color=line.get_color(), alpha=0.75, label=variant)
            for name, value in (("p50", p50), ("p99", p99)):
                hist.axvline(value, linestyle="--", label=f"{name}: {value:.3g} ms")
    for deadline in _DEADLINES_MS:
        cdf.axvline(deadline, linestyle=":", color="0.35", label=f"{deadline} ms deadline")
    cdf.set(xlabel="Solve time (ms)", ylabel="Empirical CDF")
    cdf.yaxis.set_major_formatter(PercentFormatter(1))
    cdf.legend(fontsize=7, ncols=2)
    hist.set(xlabel="Solve time (ms)", ylabel="Steps")
    hist.legend()
    return fig, supplement


def _margins(ax: Axes, lap: _Row, *, stacked: bool) -> None:
    margins = lap.get("margins_m", {})
    if not margins or "time_s" not in lap:
        _missing(ax, "by-source margin trace")
        return
    if stacked:
        ax.stackplot(lap["time_s"], *margins.values(), labels=list(margins))
    else:
        for name, values in margins.items():
            ax.plot(lap["time_s"], values, label=name)
    ax.set(xlabel="Time (s)", ylabel="Source contributions (m)")
    ax.legend()


def _interventions(lap: _Row) -> tuple[Figure, Figure]:
    fig, (steering, throttle, margins) = _figure("Interventions along the showcase lap", 3)
    _line_panel(
        steering,
        lap,
        {"proposed_steer_rad": "Proposed", "filtered_steer_rad": "Filtered"},
        "Steering (rad)",
    )
    _line_panel(
        throttle,
        lap,
        {"proposed_throttle": "Proposed", "filtered_throttle": "Filtered"},
        "Throttle (normalized)",
    )
    _margins(margins, lap, stacked=True)
    supplement, (ax,) = _figure("Tightening margins along the showcase lap")
    _margins(ax, lap, stacked=False)
    return fig, supplement


def _nav(run: Path, evidence: _Row) -> Figure:
    fig, (overlay, distance, timing) = _figure("Demo 2: navigation trials", 3)
    if "rviz_image" in evidence:
        overlay.imshow(imread(run / evidence["rviz_image"]))
        overlay.set_axis_off()
        overlay.set_title("RViz corridor overlay")
    else:
        _missing(overlay, "RViz corridor overlay")
    for ax, key, label, scale in (
        (distance, "min_obstacle_distance_m", "Minimum obstacle distance (m)", 1),
        (timing, "solve_time_s", "Solve time (ms)", 1000),
    ):
        groups: dict[str, list[float]] = defaultdict(list)
        for trial in evidence.get("trials", []):
            groups[trial["variant"]].append(trial[key] * scale)
        if groups:
            names = sorted(groups)
            ax.boxplot([groups[n] for n in names])
            ax.set_xticks(range(1, len(names) + 1), [f"{n} (n={len(groups[n])})" for n in names])
            ax.set_ylabel(label)
        else:
            _missing(ax, label.lower() + " trial measurements")
    return fig


def _friction(episodes: list[_Row]) -> Figure:
    fig, (ax,) = _figure("Lap time vs. episode friction")
    groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    incomplete: dict[str, int] = defaultdict(int)
    for row in episodes:
        if row.get("lap_time_s") is not None and row.get("friction_mu") is not None:
            groups[row["variant"]].append((row["friction_mu"], row["lap_time_s"]))
        else:
            incomplete[row["variant"]] += 1
    for variant, pairs in sorted(groups.items()):
        ax.scatter(*zip(*pairs, strict=True), label=variant)
    if groups:
        ax.set(xlabel="Friction coefficient μ", ylabel="Lap time (s)")
        ax.legend()
    else:
        _missing(ax, "paired friction and lap-time measurements")
    if incomplete:
        ax.text(
            1.02,
            1,
            "Not plottable (episodes)\n"
            + "\n".join(f"{v}: {n}" for v, n in sorted(incomplete.items())),
            transform=ax.transAxes,
            va="top",
            fontsize=7,
        )
    return fig


def _table(title: str, rows: list[_Row]) -> str:
    if not rows:
        return f"## {title}\n\nNo records.\n"
    columns = list(dict.fromkeys(key for row in rows for key in row))

    def cell(value: object) -> str:
        if value is None:
            return "—"
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        return text.replace("|", r"\|").replace("\n", " ")

    def line(values: list[object]) -> str:
        return "| " + " | ".join(map(cell, values)) + " |"

    return "\n".join(
        [
            f"## {title}\n",
            line(columns),
            line(["---"] * len(columns)),
            *(line([row.get(key) for key in columns]) for row in rows),
            "",
        ]
    )


def _results(stats: _Row, summary: _Row) -> str:
    variants = []
    for variant, row in sorted(stats["variants"].items()):
        observed = row["observed_episodes"]
        variants.append(
            {
                "variant": variant,
                "observed_violation_rate": row["violating_episodes"] / observed
                if observed
                else None,
                **row,
            }
        )
    return "\n".join(
        [
            "# Benchmark results",
            "\nGenerated from `stats.json` and `summary.json`. Rates are fractions. "
            "Observed violations and adverse outcomes (including failed seeds) are separate.",
            _table("Episode statistics", variants),
            _table(
                f"Paired comparisons vs. {stats['reference']}",
                [
                    {"variant": variant, **row}
                    for variant, row in sorted(stats["comparisons"].items())
                ],
            ),
            _table("Run summary", summary["variants"]),
        ]
    )


def _read_run_mc_summary(run: Path) -> _Row:
    """Build the summary from ``run_mc`` per-variant logs when no summary.json exists."""
    variants: list[_Row] = []
    episodes: list[_Row] = []
    for folder in sorted(path for path in run.iterdir() if path.is_dir()):
        smoke = folder / "smoke_summary.json"
        if smoke.is_file():
            variants.append(_read_json(smoke))
        for log in sorted(folder.glob("episode_*.parquet")):
            if not log.name.endswith(".timing.parquet"):
                episode = {"variant": folder.name, "episode": log.stem}
                outcome = read_episode_outcome(log)
                if outcome is not None:
                    episode.update(outcome)
                episodes.append(episode)
    if not variants and not episodes:
        raise FileNotFoundError(f"{run} has no summary.json and no run_mc variant outputs")
    return {"variants": variants, "episodes": episodes}


def render(run: Path, out: Path) -> None:
    """Render the available benchmark evidence and identify missing measurements."""
    stats = _read_json(run / "stats.json")
    summary_path = run / "summary.json"
    summary = _read_json(summary_path) if summary_path.is_file() else _read_run_mc_summary(run)
    extra_path = run / "figure_summary.json"
    extra = _read_json(extra_path) if extra_path.is_file() else {}
    paths: dict[str, dict[int, Path]] = defaultdict(dict)
    samples: dict[str, list[np.ndarray]] = defaultdict(list)
    measured_stages: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for row in summary["episodes"]:
        variant = row["variant"]
        path = run / variant / f"{row['episode']}.parquet"
        manifest = path.with_suffix(".manifest.json")
        if path.is_file() and manifest.is_file():
            row.setdefault("seed", _read_json(manifest)["seeds"]["episode"])
            paths[variant][row["seed"]] = path
        timing = path.with_suffix(".timing.parquet")
        if timing.is_file() or path.is_file():
            source = timing if timing.is_file() else path
            with pq.ParquetFile(source) as parquet:
                fields = parquet.schema_arrow.names
                if "solve_time_s" in fields:
                    columns = [name for name in ("solve_time_s", "total_time_s") if name in fields]
                    data = parquet.read(columns=columns)
                    times = data["solve_time_s"].to_numpy()
                    if not times.size or not np.isfinite(times).all() or np.any(times < 0):
                        raise ValueError(f"{source}: solve_time_s must be finite and nonnegative")
                    samples[variant].append(times)
                    if "total_time_s" in columns:
                        totals = data["total_time_s"].to_numpy()
                        if not np.isfinite(totals).all() or np.any(totals < times):
                            raise ValueError(
                                f"{source}: total_time_s must be finite and >= solve_time_s"
                            )
                        measured_stages[variant].append(
                            (times.size, float(times.sum()), float((totals - times).sum()))
                        )

    breakdown = extra.get("timing_stages_s")
    if not breakdown:
        breakdown = {}
        for variant, measurements in measured_stages.items():
            if len(measurements) == len(samples[variant]):
                count, solve, other = map(sum, zip(*measurements, strict=True))
                breakdown[variant] = {"Solve": solve / count, "Other filter time": other / count}
    episodes_path = run / "episodes.parquet"
    episodes = (
        pq.read_table(episodes_path).to_pylist() if episodes_path.is_file() else summary["episodes"]
    )
    lap = extra.get("lap", {})
    out.mkdir(parents=True, exist_ok=True)
    with style.context(_STYLE):
        timing, histogram = _timing(samples, breakdown)
        interventions, margins = _interventions(lap)
        for name, figure in (
            ("fig1_track", _track_trace(run, paths)),
            ("fig2_pareto", _pareto(stats, episodes)),
            ("fig3_ablation", _ablation(extra.get("ablations", []))),
            ("fig4_calibration", _calibration(extra.get("reliability", []), lap)),
            ("fig5_timing", timing),
            ("fig6_interventions", interventions),
            ("fig7_navigation", _nav(run, extra.get("nav", {}))),
            ("figS1_lap_time_friction", _friction(episodes)),
            ("figS2_margins", margins),
            ("figS3_solve_time_histogram", histogram),
        ):
            figure.savefig(out / f"{name}.svg")
    (out / "results.md").write_text(_results(stats, summary), encoding="utf-8")


def main() -> None:
    """Parse the benchmark directory and optional output location."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, help="Output directory (default: RUN_DIR/figures)")
    args = parser.parse_args()
    render(args.run_dir, args.out if args.out is not None else args.run_dir / "figures")


if __name__ == "__main__":
    main()
