"""Plot the frozen seed-zero mechanism trace and summarize offline filter timing."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def pooled_timing(run: Path) -> dict:
    by_kind: dict[str, list[float]] = {}
    for path in sorted(run.glob("traces/*/*-filtered.csv")):
        with path.open(newline="", encoding="utf-8") as file:
            times = by_kind.setdefault(path.parent.name, [])
            times.extend(
                float(row["filter_call_ms"])
                for row in csv.DictReader(file)
                if row["filter_call_ms"]
            )
    return {
        kind: {"calls": len(times), "p99_ms": float(np.quantile(times, 0.99))}
        for kind, times in by_kind.items()
        if times
    }


def plot_hazard(run: Path, seed: int, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    manifest = json.loads((run / "scenes.json").read_text())
    scene = next(s for s in manifest["scenes"] if s["kind"] == "hazard" and s["seed"] == seed)
    tolerance = manifest["config"]["filter"]["passthrough_tol"]
    radius = manifest["config"]["radii_m_robot"]
    fig, (path, command, gaps) = plt.subplots(1, 3, figsize=(12.5, 3.8), layout="constrained")
    for i, (center, obstacle) in enumerate(zip(scene["centers"], scene["radii"], strict=True)):
        path.add_patch(Circle(center, obstacle, color="0.5", alpha=0.25))
        path.add_patch(
            Circle(
                center,
                obstacle + radius,
                fill=False,
                ls=":",
                ec="0.55",
                label="Contact boundary" if i == 0 else None,
            )
        )
    path.plot(*scene["state"][:2], "kd", markersize=4, label="Shared start")
    for arm, color, style in (("raw", "#C34132", "--"), ("filtered", "#205AA7", "-")):
        trace = np.genfromtxt(
            run / "traces" / "hazard" / f"{seed}-{arm}.csv",
            delimiter=",",
            names=True,
            encoding="utf-8",
        )
        trace = np.atleast_1d(trace)
        path.plot(trace["x_m"], trace["y_m"], style, c=color, lw=2, label=arm)
        tick_indices = np.flatnonzero(np.isfinite(trace["command_time_s"]))
        _, positions = np.unique(trace["command_time_s"][tick_indices], return_index=True)
        ticks = trace[tick_indices[positions]]
        if len(ticks):
            command.step(
                np.r_[ticks["command_time_s"], trace[-1]["time_s"]],
                np.r_[ticks["applied_mps"], ticks[-1]["applied_mps"]],
                where="post",
                c=color,
                ls=style,
                label=arm,
            )
        gaps.plot(trace["time_s"], trace["gap_m"], style, c=color, label=arm)
        closest = trace[np.argmin(trace["gap_m"])]
        gaps.plot(closest["time_s"], closest["gap_m"], "o", c=color, ms=4)
        path.plot(closest["x_m"], closest["y_m"], "o", c=color, ms=4)
        changes = (
            np.maximum(
                abs(ticks["applied_mps"] - ticks["proposal_mps"]),
                abs(ticks["applied_radps"] - ticks["proposal_radps"]),
            )
            > tolerance
        )
        if np.any(changes):
            first = ticks["command_time_s"][np.argmax(changes)]
            for axis in (command, gaps):
                axis.axvline(first, c=color, alpha=0.7, ls=":", label="First intervention")
        hit = trace[trace["gap_m"] <= 0]
        if len(hit):
            gaps.axvline(hit[0]["time_s"], c=color, alpha=0.7, ls="--", label=f"{arm} contact")
    path.autoscale()
    path.set(xlabel="World x (m)", ylabel="World y (m)", title="Paths and obstacle discs")
    path.set_aspect("equal")
    command.axhline(manifest["config"]["proposal"][0], ls=":", c="0.35", label="Proposal")
    command.set(xlabel="Simulation time (s)", ylabel="Commanded speed (m/s)", title="Command")
    gaps.axhline(0, c="0.35", ls=":", label="Contact boundary")
    gaps.set(xlabel="Simulation time (s)", ylabel="Sampled gap (m)", title="Physical clearance")
    for axis in (path, command, gaps):
        axis.legend(fontsize=7)
    fig.suptitle(f"Known regression scene {seed} (simulation only); dots mark closest approach")
    with output.open("xb") as file:
        fig.savefig(file, format="png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(pooled_timing(args.run), indent=2))
    if args.plot:
        plot_hazard(args.run, args.seed, args.plot)


if __name__ == "__main__":
    main()
