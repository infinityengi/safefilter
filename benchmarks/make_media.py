"""Generate a paired corner replay and trade-off plot after running summarize_runs.py."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from matplotlib import style
from matplotlib.animation import PillowWriter
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from safefilter.models.track import Track
from safefilter.types import FloatArray

_STYLE = Path(__file__).resolve().parents[1] / "safefilter_style.mplstyle"


def _xy(track: Track, s_m: FloatArray, n_m: FloatArray) -> FloatArray:
    return np.array(
        [
            track.frenet_to_cartesian(float(s), float(n), 0.0)[:2]
            for s, n in zip(s_m, n_m, strict=True)
        ]
    )


def _corner_trace(
    path: Path, track: Track, start_m: float, length_m: float
) -> tuple[FloatArray, FloatArray]:
    data = pq.read_table(path, columns=["step", "s_m", "n_m"])
    step, s_m, n_m = (np.asarray(data[name].to_numpy(), dtype=float) for name in data.column_names)
    if not np.isfinite([step, s_m, n_m]).all() or np.any(np.diff(step) <= 0):
        raise ValueError(
            f"{path}: positions and steps must be finite and steps strictly increasing"
        )
    inside = np.flatnonzero((s_m - start_m) % track.length_m <= length_m)
    if not inside.size:
        raise ValueError(f"{path}: episode did not reach the selected corner")
    # Keep one visit rather than connecting multiple laps across the crop.
    visit = np.split(inside, np.flatnonzero(np.diff(inside) > 1) + 1)[0]
    return step[visit], _xy(track, s_m[visit], n_m[visit])


def _hero(episodes: tuple[Path, Path], start_m: float, end_m: float, output: Path) -> None:
    manifests = [
        json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        for path in episodes
    ]
    cfg, other = (m["resolved_config"] for m in manifests)
    width_m = float(cfg["env"]["vehicle_width_m"])
    if (
        manifests[0]["seeds"]["episode"] != manifests[1]["seeds"]["episode"]
        or cfg["policy"] != other["policy"]
        or cfg["track_source"] != other["track_source"]
        or width_m != other["env"]["vehicle_width_m"]
    ):
        raise ValueError("the hero episodes must share a seed, policy, track and vehicle width")

    if cfg["track_source"] == "synthetic_circle":
        angle = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
        track = Track(
            np.column_stack((50 * np.cos(angle), 50 * np.sin(angle), np.full((64, 2), 5.0)))
        )
    else:
        track = Track.from_csv(cfg["track_source"])
    if not all(0 <= s <= track.length_m for s in (start_m, end_m)):
        raise ValueError("corner endpoints must lie within one lap")
    length_m = (end_m - start_m) % track.length_m
    if length_m == 0:
        raise ValueError("corner endpoints must bound a nonempty section shorter than a lap")
    traces = [_corner_trace(path, track, start_m, length_m) for path in episodes]
    s_m = np.linspace(start_m, start_m + length_m, 200)
    right_m, left_m = np.array([track.widths(float(s)) for s in s_m]).T
    half_width = width_m / 2
    if not np.isfinite(width_m) or width_m <= 0 or np.any(left_m + right_m <= width_m):
        raise ValueError("vehicle width must be positive and smaller than the corner track width")

    fig = Figure(figsize=(5, 4), layout="constrained")
    ax = fig.subplots()
    right, left = _xy(track, s_m, -right_m), _xy(track, s_m, left_m)
    tube = np.vstack(
        (_xy(track, s_m, half_width - right_m), _xy(track, s_m, left_m - half_width)[::-1])
    )
    ax.fill(*tube.T, color="tab:blue", alpha=0.15, label="Track corridor (vehicle clearance)")
    for edge in (right, left):
        ax.plot(*edge.T, color="0.35", linewidth=1)
    lines = [
        ax.plot([], [], color=color, linestyle=linestyle, marker="o", markevery=[-1], label=label)[
            0
        ]
        for color, linestyle, label in (
            ("tab:red", "--", "Unfiltered"),
            ("tab:blue", "-", "Filtered"),
        )
    ]
    ax.update_datalim(np.vstack([xy for _, xy in traces]))
    ax.autoscale_view()
    title = (
        "Synthetic smoke-test replay"
        if cfg["track_source"] == "synthetic_circle"
        else ("Paired corner replay")
    )
    ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)", title=title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)

    first = min(step[0] for step, _ in traces)
    last = max(step[-1] for step, _ in traces)
    steps = np.linspace(first, last, min(50, int(last - first) + 1))
    with PillowWriter(fps=10).saving(fig, output, dpi=80) as writer:
        for frame_step in steps:
            for line, (step, xy) in zip(lines, traces, strict=True):
                end = np.searchsorted(step, frame_step, side="right")
                line.set_data(xy[:end, 0], xy[:end, 1])
            writer.grab_frame()


def _intervention_interval(paths: list[Path], rate: float, rng: np.random.Generator) -> FloatArray:
    counts = []
    for path in paths:
        data = pq.read_table(path, columns=["intervened"])
        counts.append((np.count_nonzero(data["intervened"].to_numpy()), data.num_rows))
    interventions, steps = np.array(counts).T
    if not np.isclose(interventions.sum() / steps.sum(), rate):
        raise ValueError("intervention rates differ from the Parquet logs; regenerate summary.json")

    # Resample whole episodes: adjacent control steps are not independent.
    sample = rng.integers(len(paths), size=(2000, len(paths)))
    rates = interventions[sample].sum(axis=1) / steps[sample].sum(axis=1)
    return np.percentile(rates, [2.5, 97.5])


def _tradeoff(run_dir: Path, output: Path, seed: int) -> None:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if not summary["variants"]:
        raise ValueError("summary.json must contain at least one variant")
    rng = np.random.default_rng(seed)
    fig = Figure(figsize=(7, 5), layout="constrained")
    ax = fig.subplots()
    for row in summary["variants"]:
        variant = row["variant"]
        x, y = row["intervention_rate"], row["episode_violation_rate"]
        paths = [
            run_dir / variant / f"{episode['episode']}.parquet"
            for episode in summary["episodes"]
            if episode["variant"] == variant
        ]
        if not paths:
            raise ValueError(f"summary.json must list episodes for {variant}")
        low_x, high_x = _intervention_interval(paths, x, rng)
        point = ax.scatter(x, y, label=f"{variant}: {x:.1%}, {y:.1%}", zorder=3)
        color = point.get_facecolor()[0]
        ax.hlines(y, low_x, high_x, colors=color)
        ax.vlines(x, row["ci95_low"], row["ci95_high"], colors=color)
    ax.set(
        xlabel="Intervention rate (steps; episode bootstrap CI)",
        ylabel="Violation rate (episodes; Clopper-Pearson CI)",
        title="Violations vs interventions (95% confidence intervals)",
        xlim=(-0.04, 1.04),
        ylim=(-0.04, 1.04),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(
        title="Variant: interventions, violations",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncols=2,
    )
    fig.savefig(output, metadata={"Date": None})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Benchmark run directory with summary.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--unfiltered", default="B0_no_filter", help="Unfiltered variant")
    parser.add_argument("--filtered", required=True, help="Filtered variant")
    parser.add_argument(
        "--episode", type=int, default=0, help="Paired episode index for the replay"
    )
    parser.add_argument("--corner-start-m", type=float, required=True)
    parser.add_argument("--corner-end-m", type=float, required=True, help="May wrap past lap start")
    parser.add_argument("--seed", type=int, default=0, help="Intervention CI bootstrap seed")
    args = parser.parse_args()
    if args.unfiltered == args.filtered:
        parser.error("unfiltered and filtered variants must differ")
    episodes = (
        args.run_dir / args.unfiltered / f"episode_{args.episode:04d}.parquet",
        args.run_dir / args.filtered / f"episode_{args.episode:04d}.parquet",
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with style.context(_STYLE):
        _hero(episodes, args.corner_start_m, args.corner_end_m, args.out_dir / "hero.gif")
        _tradeoff(args.run_dir, args.out_dir / "violations_vs_interventions.svg", args.seed)


if __name__ == "__main__":
    main()
