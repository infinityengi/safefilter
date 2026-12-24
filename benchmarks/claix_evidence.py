"""Rebuild the docs/results.md section 9 tables and figure from a verified CLAIX bundle.

The bundle is only read. Summaries, statistics, tables and the figure go to --out.
"""

import argparse
import contextlib
import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import summarize_runs
from matplotlib import style
from matplotlib.figure import Figure
from stats import compare, mcnemar_exact

_SUITES = {
    "m8": ("m8", "M_full_quad"),
    **{
        f"m7_dev_{x}": (f"m7/dev-r2/xi_{x}", "B2_nominal_psf")
        for x in ("0_35", "0_5", "0_7", "0_9")
    },
    "m7_heldout": ("m7/heldout/xi_0_9", "B2_nominal_psf"),
    "spielberg": ("lap/spielberg", "B4_oracle_mpc"),
    "hockenheim": ("lap/hockenheim", "B4_oracle_mpc"),
}
_STEP_S = 0.02
_OLD_HORIZON_STEPS = 15_000
_Row = dict[str, Any]


def _episodes(folder: Path) -> list[Path]:
    paths = sorted(folder.glob("episode_*.parquet"))
    return [p for p in paths if not p.name.endswith(".timing.parquet")]


def _first(path: Path) -> tuple[int | None, float | None]:
    data = pq.read_table(path, columns=["off_track", "s_m"])
    off = data["off_track"].to_numpy(zero_copy_only=False).astype(bool)
    if not off.any():
        return None, None
    step = int(off.argmax())
    return step, float(data["s_m"][step].as_py())


def _summarize(run: Path) -> _Row:
    argv, sys.argv = sys.argv, ["summarize_runs.py", str(run)]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            summarize_runs.main()
    finally:
        sys.argv = argv
    return json.loads((run / "summary.json").read_text())


def _suite(run: Path, reference: str) -> _Row:
    summary = {row["variant"]: row for row in _summarize(run)["variants"]}
    report = compare(run, reference=reference)
    (run / "stats.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    rows = {}
    violated = {}
    for variant, stats in report["variants"].items():
        paths = _episodes(run / variant)
        firsts = [_first(path) for path in paths]
        violated[variant] = [step is not None for step, _ in firsts]
        modes: Counter[int] = Counter()
        totals = []
        for path in paths:
            modes.update(pq.read_table(path, columns=["mode"])["mode"].to_pylist())
            timing = pq.read_table(path.with_suffix(".timing.parquet"), columns=["total_time_s"])
            totals.append(timing["total_time_s"].to_numpy())
        steps = sum(modes.values())
        pair = report["comparisons"].get(variant, {})
        rows[variant] = {
            "episodes": stats["observed_episodes"],
            "violating": stats["violating_episodes"],
            "ci95": stats["violation_ci95"],
            "completed": stats["completed_episodes"],
            "hard_infeasible_rate": stats["hard_infeasible_rate"],
            "progress_mps": summary[variant]["mean_progress_mps"],
            "stop_share": modes[3] / steps,
            "total_ms_p50_p99": (1e3 * np.percentile(np.concatenate(totals), [50, 99])).tolist(),
            "lap_loss_pct": pair.get("median_lap_time_loss_pct"),
            "lap_pairs": pair.get("n_lap_time_pairs"),
            "first_violation_steps": [step for step, _ in firsts if step is not None],
            "first_violation_s_m": [s for _, s in firsts if s is not None],
        }
    base = "B2_nominal_psf"
    for variant, row in rows.items():
        if base in rows and variant != base:
            pairs = list(zip(violated[variant], violated[base], strict=True))
            row["violation_only_vs_b2"] = {
                "variant_only": sum(a and not b for a, b in pairs),
                "b2_only": sum(b and not a for a, b in pairs),
                "mcnemar_p": mcnemar_exact(violated[variant], violated[base]),
            }
    return rows


def _replays(bundle: Path) -> list[_Row]:
    rows = []
    for line in (bundle / "BUNDLE_README.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or "`original/runs/" not in line:
            continue
        cells = [cell.strip(" `") for cell in line.split("|")]
        manifest = bundle / "c4_baselines" / cells[4]
        base = manifest.with_name(manifest.name.replace(".manifest.json", ".parquet"))
        (new,) = _episodes_recursive(bundle / "replays" / cells[2])
        reasons = pq.read_table(new, columns=["reason"])["reason"].to_pylist()
        rows.append(
            {
                "label": cells[2],
                "baseline_git_sha": json.loads(manifest.read_text())["git_sha"],
                "byte_identical": base.read_bytes() == new.read_bytes(),
                "baseline_first_violation": _first(base)[0],
                "replay_first_violation": _first(new)[0],
                "enters_low_certainty_stop": "low_certainty" in reasons,
            }
        )
    return rows


def _episodes_recursive(folder: Path) -> list[Path]:
    paths = folder.rglob("episode_*.parquet")
    return [p for p in paths if not p.name.endswith(".timing.parquet")]


def _markdown(tables: dict[str, _Row]) -> str:
    lines = []
    for suite, rows in tables.items():
        lines += [
            f"### {suite}",
            "",
            "| Variant | Violating (95% CI) | Laps completed | Lap-time loss vs B4 (pairs) "
            "| Hard infeasible | Progress (m/s) | STOP share | Full call p50 / p99 (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for variant, r in rows.items():
            low, high = r["ci95"]
            loss = (
                "–"
                if r["lap_loss_pct"] is None
                else f"{r['lap_loss_pct']:+.1f}% ({r['lap_pairs']})"
            )
            rate = r["hard_infeasible_rate"]
            laps = (
                f"{r['completed']}/{r['episodes']}" if suite in ("spielberg", "hockenheim") else "–"
            )
            lines.append(
                f"| `{variant}` | {r['violating']}/{r['episodes']} [{low:.2%}, {high:.2%}] "
                f"| {laps} | {loss} | {'–' if variant == 'B0_no_filter' else f'{rate:.2%}'} "
                f"| {r['progress_mps']:.2f} | {r['stop_share']:.1%} "
                f"| {r['total_ms_p50_p99'][0]:.2f} / {r['total_ms_p50_p99'][1]:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def _figure(tables: dict[str, _Row]) -> Figure:
    fig = Figure(figsize=(8, 3.4), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, suite in zip(axes, ("spielberg", "hockenheim"), strict=True):
        for variant in ("B0_no_filter", "B2_nominal_psf", "M_full_quad", "B4_oracle_mpc"):
            row = tables[suite][variant]
            times = np.sort(np.array(row["first_violation_steps"]) * _STEP_S)
            x = np.concatenate(([0], times, [1200]))
            y = np.concatenate(([0], np.arange(1, len(times) + 1), [len(times)])) / row["episodes"]
            ax.step(x, 100 * y, where="post", label=variant)
        ax.axvline(_OLD_HORIZON_STEPS * _STEP_S, color="0.4", ls="--", lw=1)
        ax.text(290, 50, "earlier runs\nstopped here", fontsize=7, color="0.3", ha="right")
        ax.set(
            title=suite.capitalize(), xlabel="Simulated time (s)", xlim=(0, 1200), ylim=(-2, 102)
        )
    axes[0].set_ylabel("Episodes with a violation (%)")
    axes[0].legend(fontsize=7, loc="center right")
    return fig


def main() -> None:
    """Write tables.json, tables.md, replays.json and first_violations.svg."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Extracted, checksum-verified bundle")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    tables = {}
    for name, (relative, reference) in _SUITES.items():
        run = args.out / name
        run.mkdir()
        for variant in sorted((args.bundle / "merged" / relative).iterdir()):
            if variant.is_dir():
                (run / variant.name).symlink_to(variant.resolve())
        tables[name] = _suite(run, reference)
    (args.out / "tables.json").write_text(json.dumps(tables, indent=1, allow_nan=False) + "\n")
    (args.out / "tables.md").write_text(_markdown(tables), encoding="utf-8")
    (args.out / "replays.json").write_text(json.dumps(_replays(args.bundle), indent=1) + "\n")
    with style.context(Path(__file__).resolve().parents[1] / "safefilter_style.mplstyle"):
        _figure(tables).savefig(args.out / "first_violations.svg")


if __name__ == "__main__":
    main()
