"""Reproduce the paired differential-drive advantage study (simulation only)."""

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from safefilter import SafetyFilter
from safefilter.backup.diffdrive_brake import DiffDriveBrake
from safefilter.config import FilterConfig
from safefilter.models import DiffDrive, DiffDriveParams
from safefilter.solvers import AcadosDiffDriveBackend
from safefilter.types import FilterMode, FloatArray

if __package__:
    from .stats import bootstrap_ci, clopper_pearson, holm, mcnemar_exact
else:
    from stats import bootstrap_ci, clopper_pearson, holm, mcnemar_exact

DT = 0.05
TICKS = 100
RADIUS = 0.22
PROPOSAL = (0.55, 0.0)
PROGRESS_TARGET = 2.0
CONFIG = FilterConfig(horizon=20, n_fine=20, dt_fine=DT, deadline_s=10)
MARGIN = 0.015
THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.30)
OUTCOMES = ("complete", "contact", "failed")


@dataclass(frozen=True)
class Scene:
    seed: int
    kind: str
    state: FloatArray
    centers: FloatArray
    radii: FloatArray

    def record(self) -> dict:
        return {
            "seed": self.seed,
            "kind": self.kind,
            "state": self.state.tolist(),
            "centers": self.centers.tolist(),
            "radii": self.radii.tolist(),
        }

    def digest(self) -> str:
        payload = json.dumps(self.record(), sort_keys=True, allow_nan=False)
        return sha256(payload.encode()).hexdigest()


@dataclass
class Episode:
    seed: int
    kind: str
    scene_hash: str
    arm: str
    outcome: str
    min_gap_m: float | None = None
    first_contact_s: float | None = None
    progress_m: float = 0.0
    ticks: int = 0
    interventions: int = 0
    stop_ticks: int = 0
    fallback_ticks: int = 0
    solver_failures: int = 0
    duration_s: float = 0.0
    elapsed_s: float = 0.0
    error: str = ""


def clearance_m(x: FloatArray, centers: FloatArray, radii: FloatArray) -> float:
    """Signed surface clearance in metres, independent of solver predictions."""
    if (
        x.shape != (5,)
        or radii.ndim != 1
        or not radii.size
        or centers.shape != (radii.size, 2)
        or not all(np.isfinite(a).all() for a in (x, centers, radii))
        or np.any(radii <= 0)
    ):
        raise ValueError("expected finite state and disc arrays with positive radii")
    return float(np.min(np.linalg.norm(x[:2] - centers, axis=1) - (radii + RADIUS)))


def make_scene(seed: int, *, clear: bool = False) -> Scene:
    rng = np.random.default_rng(seed)
    x = np.zeros(5)
    x[:3] = rng.uniform([-2, -2, -np.pi], [2, 2, np.pi])
    radii = rng.uniform(0.04, 0.18, 8)
    angles = x[2] + rng.uniform(-np.pi, np.pi, 8)
    angles[0] = x[2]
    distance = RADIUS + radii + rng.uniform(0.7, 1.5, 8)
    distance[0] = RADIUS + radii[0] + rng.uniform(0.12, 0.65)
    if clear:
        distance[:] = 5.0
    centers = x[:2] + distance[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    return Scene(seed, "clear" if clear else "hazard", x, centers, radii)


def make_brake_scene(seed: int) -> Scene:
    rng = np.random.default_rng(seed)
    intersects = seed % 2 == 0
    distance = rng.uniform(0.65, 1.50)
    offset = rng.uniform(*((0.0, 0.25) if intersects else (0.37, 0.55)))
    sign = 1 if seed % 4 < 2 else -1
    bearings = np.linspace(0, 2 * np.pi, 7, endpoint=False)
    centers = 5 * np.column_stack((np.cos(bearings), np.sin(bearings)))
    centers = np.vstack(([distance, sign * offset], centers))
    radii = np.array([0.10, *([0.08] * 7)])
    # The first disc lies within the first two metres of the nominal straight path.
    closest = np.column_stack((np.clip(centers[:, 0], 0, PROGRESS_TARGET), np.zeros(8)))
    if (np.min(np.linalg.norm(centers - closest, axis=1) - radii - RADIUS) <= 0) != intersects:
        raise ValueError(f"scene {seed} disagrees with its nominal path label")
    return Scene(seed, "hazard" if intersects else "passable", np.zeros(5), centers, radii)


def brake_command(
    scene: Scene, x: FloatArray, threshold: float, brake: DiffDriveBrake, proposal: FloatArray
) -> FloatArray:
    return brake(x) if clearance_m(x, scene.centers, scene.radii) <= threshold else proposal


def run_arm(
    scene: Scene,
    arm: str,
    model: DiffDrive,
    *,
    psf: SafetyFilter | None = None,
    threshold: float | None = None,
) -> tuple[Episode, list[dict]]:
    if arm not in ("raw", "filtered", "brake"):
        raise ValueError(f"unknown arm {arm}")
    if (arm == "filtered" and psf is None) or (arm == "brake" and threshold is None):
        raise ValueError("filtered and brake arms require their configured controller")
    start = monotonic()
    episode = Episode(scene.seed, scene.kind, scene.digest(), arm, "complete")
    trace: list[dict] = []
    x = scene.state.copy()
    ux = np.asarray(PROPOSAL)
    heading = np.array([np.cos(x[2]), np.sin(x[2])])
    brake = DiffDriveBrake(model) if arm == "brake" else None
    applied, mode, reason, status = ux, "initial", "", None

    def sample(time_s: float, command_s: float | None, call_ms: float | None) -> bool:
        gap = clearance_m(x, scene.centers, scene.radii)
        episode.duration_s = time_s
        episode.progress_m = float((x[:2] - scene.state[:2]) @ heading)
        episode.min_gap_m = gap if episode.min_gap_m is None else min(episode.min_gap_m, gap)
        trace.append(
            {
                "time_s": time_s,
                "command_time_s": command_s,
                "x_m": x[0],
                "y_m": x[1],
                "heading_rad": x[2],
                "speed_mps": x[3],
                "yaw_rate_radps": x[4],
                "proposal_mps": ux[0],
                "proposal_radps": ux[1],
                "applied_mps": applied[0],
                "applied_radps": applied[1],
                "gap_m": gap,
                "mode": mode,
                "reason": reason,
                "solver_status": status,
                "filter_call_ms": call_ms,
            }
        )
        if gap <= 0:
            episode.outcome, episode.first_contact_s = "contact", time_s
        return gap <= 0

    try:
        if not sample(0, None, None):
            context = {
                "params": np.tile(np.column_stack((scene.centers, scene.radii)).ravel(), (21, 1)),
                "margins": np.full((21, scene.radii.size), MARGIN),
            }
            if psf is not None and arm == "filtered":
                psf.reset(x)  # Also resets the native warm start.
            for tick in range(TICKS):
                call_ms = None
                if psf is not None and arm == "filtered":
                    result = psf.filter(x, ux, monotonic(), context=context)
                    applied, mode, reason = result.u_safe, result.mode.name, result.reason.value
                    status = result.solver_status
                    call_ms = result.total_time_s * 1000
                    if not np.isfinite(call_ms) or call_ms < 0:
                        raise ValueError("invalid full-call time")
                    episode.solver_failures += status > 0
                    episode.stop_ticks += result.mode is FilterMode.STOP
                    episode.fallback_ticks += result.mode is not FilterMode.NOMINAL
                elif brake is not None and threshold is not None:
                    applied = brake_command(scene, x, threshold, brake, ux)
                    mode = "threshold_brake" if applied is not ux else "pass"
                else:
                    mode = "raw"
                if applied.shape != (2,) or not np.isfinite(applied).all():
                    raise ValueError("invalid applied command")
                episode.ticks += 1
                episode.interventions += bool(np.max(np.abs(applied - ux)) > CONFIG.passthrough_tol)
                start_x = x
                x = model.step(start_x, applied, DT / 2)
                if sample((tick + 0.5) * DT, tick * DT, call_ms):
                    break
                x = model.step(start_x, applied, DT)
                if sample((tick + 1) * DT, tick * DT, None):
                    break
    except Exception as exc:
        episode.outcome, episode.error = "failed", f"{type(exc).__name__}: {exc}"
    episode.elapsed_s = monotonic() - start
    return episode, trace


def _adverse(episode: Episode | None, require_progress: bool) -> bool:
    return (
        episode is None
        or episode.outcome != "complete"
        or (require_progress and episode.progress_m < PROGRESS_TARGET)
    )


def compare_arms(
    expected: dict[int, str],
    episodes: list[Episode],
    comparator: str,
    filtered: str,
    *,
    require_progress: bool = False,
) -> dict:
    index: dict[tuple[int, str], Episode] = {}
    for row in episodes:
        key = row.seed, row.arm
        if expected.get(row.seed) != row.scene_hash or row.arm not in (comparator, filtered):
            raise ValueError(f"unexpected arm, seed or scene hash: {key}")
        if key in index:
            raise ValueError(f"duplicate episode {key}")
        if row.outcome not in OUTCOMES or not np.isfinite(row.progress_m):
            raise ValueError(f"invalid outcome row {key}")
        index[key] = row
    left = [index.get((seed, comparator)) for seed in sorted(expected)]
    right = [index.get((seed, filtered)) for seed in sorted(expected)]
    a, b = [np.array([_adverse(row, require_progress) for row in arm]) for arm in (left, right)]

    def arm_summary(rows: list[Episode | None], adverse: np.ndarray) -> dict:
        observed = [row for row in rows if row is not None]
        completed = [row.progress_m for row in observed if row.outcome == "complete"]
        ticks = sum(row.ticks for row in observed)
        return {
            "planned": len(rows),
            "completed": len(completed),
            "safe_completions": sum(p >= PROGRESS_TARGET for p in completed),
            "contact": sum(row.outcome == "contact" for row in observed),
            "failed": sum(row.outcome == "failed" for row in observed),
            "missing": len(rows) - len(observed),
            "adverse": int(adverse.sum()),
            "adverse_ci95": clopper_pearson(int(adverse.sum()), len(rows)),
            "median_completed_progress_m": float(np.median(completed)) if completed else None,
            "ticks": ticks,
            "intervention_fraction": sum(row.interventions for row in observed) / ticks
            if ticks
            else None,
            "stop_ticks": sum(row.stop_ticks for row in observed),
            "fallback_ticks": sum(row.fallback_ticks for row in observed),
            "solver_failures": sum(row.solver_failures for row in observed),
        }

    observed = [
        (base.outcome == "contact", trial.outcome == "contact")
        for base, trial in zip(left, right, strict=True)
        if base is not None
        and trial is not None
        and base.outcome != "failed"
        and trial.outcome != "failed"
    ]
    difference = 100 * (a.astype(float) - b)
    return {
        "comparator": arm_summary(left, a),
        "filtered": arm_summary(right, b),
        "both": int((a & b).sum()),
        "neither": int((~a & ~b).sum()),
        "wins": int((a & ~b).sum()),
        "losses": int((~a & b).sum()),
        "effect_pp": float(difference.mean()),
        "effect_ci95_pp": bootstrap_ci(difference, np.mean, seed=0),
        "mcnemar_p": mcnemar_exact(a, b),
        "observed_pairs": len(observed),
        "contact_both": sum(base and trial for base, trial in observed),
        "contact_neither": sum(not base and not trial for base, trial in observed),
        "contact_wins": sum(base and not trial for base, trial in observed),
        "contact_losses": sum(not base and trial for base, trial in observed),
    }


def select_threshold(scores: dict[float, tuple[int, int]]) -> float:
    return min(scores, key=lambda t: (scores[t][0], -scores[t][1], t))


def _write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def _tune_brake(output: Path, model: DiffDrive) -> float:
    scenes = [make_brake_scene(seed) for seed in range(1000, 1040)]
    _write_json(output / "development_scenes.json", [scene.record() for scene in scenes])
    scores = {}
    with (output / "development.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ["threshold_m", *(field.name for field in fields(Episode))])
        writer.writeheader()
        for threshold in THRESHOLDS:
            adverse = completed = 0
            for scene in scenes:
                row, _ = run_arm(scene, "brake", model, threshold=threshold)
                writer.writerow({"threshold_m": threshold, **asdict(row)})
                adverse += _adverse(row, require_progress=False)
                completed += scene.kind == "passable" and not _adverse(row, require_progress=True)
            scores[threshold] = adverse, completed
    winner = select_threshold(scores)
    _write_json(output / "brake_threshold.json", {"threshold_m": winner, "scores": scores})
    return winner


def _grid(suite: str) -> tuple[list[Scene], tuple[str, ...]]:
    if suite == "brake":
        return [make_brake_scene(seed) for seed in range(2000, 2200)], ("raw", "brake", "filtered")
    seeds = range(200) if suite == "mechanism" else range(90000, 90003)
    return [make_scene(seed, clear=clear) for clear in (False, True) for seed in seeds], (
        "raw",
        "filtered",
    )


def run_suite(suite: str, output: Path, build_dir: Path) -> None:
    scenes, arms = _grid(suite)
    trace_root = output / "traces"
    trace_root.mkdir()
    _write_json(
        output / "scenes.json",
        {
            "suite": suite,
            "arms": arms,
            "scenes": [{**scene.record(), "hash": scene.digest()} for scene in scenes],
            "config": {
                "tick_s": DT,
                "ticks": TICKS,
                "proposal": PROPOSAL,
                "radii_m_robot": RADIUS,
                "lag_s": [0.20, 0.35],
                "margin_m": MARGIN,
                "filter": asdict(CONFIG),
                "progress_target_m": PROGRESS_TARGET,
                "argv": sys.argv,
            },
        },
    )
    model = DiffDrive(DiffDriveParams(tau_v_s=0.20, tau_omega_s=0.35))
    backend = AcadosDiffDriveBackend(model, config=CONFIG, build_dir=build_dir)
    psf = SafetyFilter(model, backend, DiffDriveBrake(model), config=CONFIG)
    threshold = _tune_brake(output, model) if suite == "brake" else None
    with (output / "episodes.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, [field.name for field in fields(Episode)])
        writer.writeheader()
        file.flush()
        for scene in scenes:
            for arm in arms:
                row, trace = run_arm(scene, arm, model, psf=psf, threshold=threshold)
                if trace:
                    folder = trace_root / scene.kind
                    folder.mkdir(exist_ok=True)
                    with (folder / f"{scene.seed}-{arm}.csv").open(
                        "x", newline="", encoding="utf-8"
                    ) as stream:
                        trace_writer = csv.DictWriter(stream, list(trace[0]))
                        trace_writer.writeheader()
                        trace_writer.writerows(trace)
                writer.writerow(asdict(row))
                file.flush()
                if row.error:
                    print(f"{scene.kind}/{scene.seed}/{arm}: {row.error}", file=sys.stderr)


def summarize(output: Path) -> dict:
    manifest = json.loads((output / "scenes.json").read_text())
    suite = manifest["suite"]
    scenes, arms = _grid(suite)
    planned = {(s.kind, s.seed): s.digest() for s in scenes}
    if manifest["arms"] != list(arms) or manifest["scenes"] != [
        {**s.record(), "hash": planned[s.kind, s.seed]} for s in scenes
    ]:
        raise ValueError("manifest does not match the frozen suite")
    episodes = []
    if (output / "episodes.csv").exists():
        with (output / "episodes.csv").open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                episode = Episode(
                    int(row["seed"]),
                    row["kind"],
                    row["scene_hash"],
                    row["arm"],
                    row["outcome"],
                    progress_m=float(row["progress_m"]),
                    ticks=int(row["ticks"]),
                    interventions=int(row["interventions"]),
                    stop_ticks=int(row["stop_ticks"]),
                    fallback_ticks=int(row["fallback_ticks"]),
                    solver_failures=int(row["solver_failures"]),
                )
                if (
                    planned.get((episode.kind, episode.seed)) != episode.scene_hash
                    or episode.arm not in arms
                ):
                    raise ValueError("episode does not match the frozen suite")
                episodes.append(episode)
    report = {}
    for comparator in arms[:-1]:
        per_kind = {}
        for kind in sorted({s.kind for s in scenes}):
            rows = [r for r in episodes if r.kind == kind and r.arm in (comparator, "filtered")]
            per_kind[kind] = compare_arms(
                {seed: digest for (group, seed), digest in planned.items() if group == kind},
                rows,
                comparator,
                "filtered",
                require_progress=kind in ("clear", "passable"),
            )
        if suite == "brake":
            adjusted = holm([row["mcnemar_p"] for row in per_kind.values()])
            for row, p in zip(per_kind.values(), adjusted, strict=True):
                row["holm_p"] = p
        report[comparator] = per_kind
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--suite", choices=["smoke", "mechanism", "brake"])
    mode.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.summarize_only:
        print(json.dumps(summarize(args.output), indent=2, allow_nan=False))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="advantage-acados-") as build_dir:
        run_suite(args.suite, args.output, Path(build_dir))
    report = summarize(args.output)
    _write_json(args.output / "summary.json", report)
    if args.suite in ("smoke", "mechanism"):
        clear = report["raw"]["clear"]["comparator"]
        if any(clear[key] for key in ("contact", "failed", "missing", "adverse")):
            raise RuntimeError("raw negative control did not complete clear with useful progress")
    if args.suite == "smoke" and any(
        row[arm][key]
        for row in report["raw"].values()
        for arm in ("comparator", "filtered")
        for key in ("failed", "missing")
    ):
        raise RuntimeError("smoke lost an arm; inspect evidence before collecting results")


if __name__ == "__main__":
    main()
