"""Summarize M11 trial manifests, clearance, contact and timing evidence."""

import argparse
import csv
import json
from collections.abc import Callable
from dataclasses import dataclass
from math import atan2, ceil, cos, isfinite, sin
from pathlib import Path
from statistics import mean

import numpy as np

if __package__:
    from .export_ros_contacts import _read_bag as _read_contacts
    from .export_ros_timing import _read_bag as _read_timing
    from .m11_clearance import WAFFLE_RADIUS_M, min_clearance
else:
    from export_ros_contacts import _read_bag as _read_contacts
    from export_ros_timing import _read_bag as _read_timing
    from m11_clearance import WAFFLE_RADIUS_M, min_clearance

_MODES = ("unfiltered", "filtered", "unfiltered-delay", "filtered-delay")
_FIELDS = (
    "mode",
    "scenarios_planned",
    "attempts",
    "goal_reached",
    "failed_trials",
    "timeouts",
    "crashes",
    "clearance_collisions",
    "clearance_inconclusive_trials",
    "missing_clearance_trials",
    "min_clearance_m",
    "contact_pairs",
    "node_rate_hz",
    "tick_p99_ms",
    "delay_samples",
    "delay_mean_ms",
    "delay_p50_ms",
    "delay_p95_ms",
    "delay_p99_ms",
    "delay_min_ms",
    "delay_max_ms",
    "delay_outside_40_80_ms",
)


@dataclass(frozen=True)
class TrialMeasurements:
    """Measurements decoded from one trial's MCAP bag."""

    clearance_m: float | None = None
    contact_pairs: int = 0
    tick_timestamps_ns: list[int] | None = None
    tick_durations_s: list[float] | None = None
    delays_s: list[float] | None = None
    clearance_error: str | None = None


class MissingWorldTransformError(ValueError):
    """Odometry was recorded but could not be mapped into the scenario frame."""


def _stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _yaw(rotation) -> float:
    return atan2(
        2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
        1.0 - 2.0 * (rotation.y * rotation.y + rotation.z * rotation.z),
    )


def _transform_point(
    x: float, y: float, translation_x: float, translation_y: float, rotation_yaw: float
) -> tuple[float, float]:
    """Transform a planar point by a map-to-odom pose."""
    return (
        translation_x + cos(rotation_yaw) * x - sin(rotation_yaw) * y,
        translation_y + sin(rotation_yaw) * x + cos(rotation_yaw) * y,
    )


def _map_position(
    frame: str,
    stamp_ns: int,
    x: float,
    y: float,
    transforms: dict[str, list[tuple[int, float, float, float]]],
    static_transforms: dict[str, tuple[float, float, float]],
) -> tuple[float, float] | None:
    if frame == "map":
        return x, y
    if frame in static_transforms:
        tx, ty, yaw = static_transforms[frame]
    else:
        frame_transforms = transforms.get(frame, [])
        if not frame_transforms:
            raise MissingWorldTransformError(f"no map-to-{frame} transform was recorded")
        matching = [transform for transform in frame_transforms if transform[0] <= stamp_ns]
        if not matching:
            return None
        _, tx, ty, yaw = max(matching, key=lambda transform: transform[0])
    return _transform_point(x, y, tx, ty, yaw)


def _read_odom_world(bag: Path) -> np.ndarray:
    """Read odometry positions transformed into the map/world frame."""
    import rosbag2_py
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message
    from tf2_msgs.msg import TFMessage

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    odometry = []
    transforms: dict[str, list[tuple[int, float, float, float]]] = {}
    static_transforms: dict[str, tuple[float, float, float]] = {}
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/odom":
            message = deserialize_message(data, Odometry)
            frame = message.header.frame_id.lstrip("/")
            odometry.append(
                (
                    _stamp_ns(message.header.stamp),
                    frame,
                    message.pose.pose.position.x,
                    message.pose.pose.position.y,
                )
            )
        elif topic in ("/tf", "/tf_static"):
            message = deserialize_message(data, TFMessage)
            for item in message.transforms:
                if item.header.frame_id.lstrip("/") != "map":
                    continue
                child = item.child_frame_id.lstrip("/")
                translation = item.transform.translation
                rotation_yaw = _yaw(item.transform.rotation)
                if topic == "/tf_static":
                    static_transforms[child] = (translation.x, translation.y, rotation_yaw)
                else:
                    transforms.setdefault(child, []).append(
                        (
                            _stamp_ns(item.header.stamp),
                            translation.x,
                            translation.y,
                            rotation_yaw,
                        )
                    )

    points = []
    for stamp_ns, frame, x, y in odometry:
        point = _map_position(frame, stamp_ns, x, y, transforms, static_transforms)
        if point is not None:
            points.append(point)
    return np.asarray(points, dtype=float).reshape((-1, 2))


def _read_trial(trial_dir: Path, scenario: dict) -> TrialMeasurements:
    bag = trial_dir / "bag"
    if not bag.is_dir() or not any(bag.glob("*.mcap")):
        return TrialMeasurements()

    contacts = _read_contacts(bag)
    timing = _read_timing(bag)
    clearance_error = None
    try:
        odom = _read_odom_world(bag)
    except MissingWorldTransformError as exc:
        odom = np.empty((0, 2))
        clearance_error = str(exc)
    clearance = min_clearance(odom, scenario["obstacles"], WAFFLE_RADIUS_M) if len(odom) else None
    ticks = [
        (timestamp, value)
        for timestamp, topic, value in timing
        if topic.endswith("tick_duration_s")
    ]
    delays = [value for _, topic, value in timing if topic.endswith("delay_s")]
    return TrialMeasurements(
        clearance_m=clearance,
        contact_pairs=len(contacts),
        tick_timestamps_ns=[timestamp for timestamp, _ in ticks],
        tick_durations_s=[value for _, value in ticks],
        delays_s=delays,
        clearance_error=clearance_error,
    )


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, ceil(percentile * len(ordered)) - 1)]


def _empty_row(mode: str, planned: int) -> dict:
    return {
        "mode": mode,
        "scenarios_planned": planned,
        "attempts": 0,
        "goal_reached": 0,
        "failed_trials": 0,
        "timeouts": 0,
        "crashes": 0,
        "clearance_collisions": 0,
        "clearance_inconclusive_trials": 0,
        "missing_clearance_trials": 0,
        "min_clearance_m": None,
        "contact_pairs": 0,
        "node_rate_hz": None,
        "tick_p99_ms": None,
        "delay_samples": 0,
        "delay_mean_ms": None,
        "delay_p50_ms": None,
        "delay_p95_ms": None,
        "delay_p99_ms": None,
        "delay_min_ms": None,
        "delay_max_ms": None,
        "delay_outside_40_80_ms": 0,
    }


def summarize_run(
    run_dir: Path,
    scenarios: list[dict],
    measurement_reader: Callable[[Path, dict], TrialMeasurements] = _read_trial,
) -> None:
    """Write per-mode CSV and Markdown summaries, retaining all trial evidence."""
    scenario_by_id = {int(scenario["id"]): scenario for scenario in scenarios}
    if len(scenario_by_id) != len(scenarios):
        raise ValueError("scenario IDs must be unique")
    rows = {mode: _empty_row(mode, len(scenarios)) for mode in _MODES}
    clearances: dict[str, list[float]] = {mode: [] for mode in _MODES}
    rates: dict[str, list[float]] = {mode: [] for mode in _MODES}
    ticks: dict[str, list[float]] = {mode: [] for mode in _MODES}
    delays: dict[str, list[float]] = {mode: [] for mode in _MODES}
    clearance_notes: dict[str, set[str]] = {mode: set() for mode in _MODES}

    for pair_dir in sorted(run_dir.glob("scenario_*")):
        scenario_id = int(pair_dir.name.removeprefix("scenario_"))
        if scenario_id not in scenario_by_id:
            raise ValueError(f"{pair_dir}: scenario ID is not in the supplied scenario file")
        scenario = scenario_by_id[scenario_id]
        for mode_dir in sorted(pair_dir.iterdir()):
            if not mode_dir.is_dir():
                continue
            mode = mode_dir.name
            if mode not in rows:
                raise ValueError(f"{mode_dir}: unknown M11 mode")
            for attempt_dir in sorted(mode_dir.glob("attempt_*")):
                row = rows[mode]
                row["attempts"] += 1
                manifest_paths = sorted(attempt_dir.rglob("manifest.json"))
                if len(manifest_paths) > 1:
                    raise ValueError(f"{attempt_dir}: expected at most one trial manifest")
                result_path = attempt_dir / "result.json"
                result = (
                    json.loads(result_path.read_text(encoding="utf-8"))
                    if result_path.exists()
                    else {}
                )
                manifest = {}
                trial_dir = None
                if manifest_paths:
                    manifest_path = manifest_paths[0]
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    trial_dir = manifest_path.parent
                    config = manifest.get("config", {})
                    if config.get("mode") != mode or int(config.get("seed", -1)) != scenario_id:
                        raise ValueError(f"{manifest_path}: mode or seed does not match its pair")
                    outcome = manifest.get("outcome")
                    if outcome not in ("started", "succeeded", "failed"):
                        raise ValueError(f"{manifest_path}: invalid outcome {outcome!r}")
                else:
                    outcome = "started"

                error = str(manifest.get("error") or result.get("error") or "")
                result_outcome = result.get("outcome")
                is_timeout = (
                    result_outcome == "timeout"
                    or "timed out" in error.lower()
                    or "timeout" in error.lower()
                )
                launcher_failed = result_outcome in ("failed", "crashed")
                trial_succeeded = outcome == "succeeded" and not is_timeout and not launcher_failed
                if trial_succeeded:
                    row["goal_reached"] += 1
                else:
                    row["failed_trials"] += 1
                if not trial_succeeded:
                    row["clearance_inconclusive_trials"] += 1
                if is_timeout:
                    row["timeouts"] += 1
                elif (
                    outcome == "started"
                    or not manifest_paths
                    or (outcome == "succeeded" and launcher_failed)
                ):
                    row["crashes"] += 1

                measurements = (
                    measurement_reader(trial_dir, scenario)
                    if trial_dir is not None
                    else TrialMeasurements()
                )
                if measurements.clearance_m is None:
                    row["missing_clearance_trials"] += 1
                    if measurements.clearance_error:
                        clearance_notes[mode].add(measurements.clearance_error)
                else:
                    clearance = float(measurements.clearance_m)
                    if not isfinite(clearance):
                        raise ValueError(f"{trial_dir}: clearance must be finite")
                    clearances[mode].append(clearance)
                    if clearance <= 0:
                        row["clearance_collisions"] += 1
                row["contact_pairs"] += measurements.contact_pairs

                tick_times = measurements.tick_timestamps_ns or []
                tick_values = measurements.tick_durations_s or []
                ticks[mode].extend(float(value) * 1000.0 for value in tick_values)
                if len(tick_times) >= 2 and tick_times[-1] > tick_times[0]:
                    rates[mode].append(
                        (len(tick_times) - 1) * 1_000_000_000.0 / (tick_times[-1] - tick_times[0])
                    )
                delays[mode].extend(
                    float(value) * 1000.0 for value in (measurements.delays_s or [])
                )

    for mode, row in rows.items():
        row["min_clearance_m"] = min(clearances[mode]) if clearances[mode] else None
        row["node_rate_hz"] = mean(rates[mode]) if rates[mode] else None
        row["tick_p99_ms"] = _percentile(ticks[mode], 0.99)
        row["delay_samples"] = len(delays[mode])
        row["delay_mean_ms"] = mean(delays[mode]) if delays[mode] else None
        row["delay_p50_ms"] = _percentile(delays[mode], 0.50)
        row["delay_p95_ms"] = _percentile(delays[mode], 0.95)
        row["delay_p99_ms"] = _percentile(delays[mode], 0.99)
        row["delay_min_ms"] = min(delays[mode]) if delays[mode] else None
        row["delay_max_ms"] = max(delays[mode]) if delays[mode] else None
        row["delay_outside_40_80_ms"] = sum(not 40.0 <= value <= 80.0 for value in delays[mode])

    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows[mode] for mode in _MODES)

    lines = [
        "# M11 sweep summary",
        "",
        "| Mode | Attempts | Goals | Failures | Timeouts | Crashes | D3 collisions | "
        "Clearance inconclusive | Missing clearance | Min clearance (m) | "
        "Mean node rate (Hz) | Tick p99 (ms) | "
        "Delay n | Mean | p50 | p95 | p99 | Min | Max | Outside 40-80 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in _MODES:
        row = rows[mode]
        values = [
            mode,
            row["attempts"],
            row["goal_reached"],
            row["failed_trials"],
            row["timeouts"],
            row["crashes"],
            row["clearance_collisions"],
            row["clearance_inconclusive_trials"],
            row["missing_clearance_trials"],
            _display(row["min_clearance_m"]),
            _display(row["node_rate_hz"]),
            _display(row["tick_p99_ms"]),
            row["delay_samples"],
            _display(row["delay_mean_ms"]),
            _display(row["delay_p50_ms"]),
            _display(row["delay_p95_ms"]),
            _display(row["delay_p99_ms"]),
            _display(row["delay_min_ms"]),
            _display(row["delay_max_ms"]),
            row["delay_outside_40_80_ms"],
        ]
        lines.append("| " + " | ".join(map(str, values)) + " |")
    lines.extend(
        [
            "",
            (
                "timeouts and crashes are not successful trials; every attempt remains "
                "in the denominator."
            ),
            (
                "D3 collision counts use sampled signed clearance (<= 0). Missing "
                "odometry/transform is reported as missing; positive clearance from a "
                "failed, timed-out, crashed or incomplete attempt is inconclusive, not "
                "evidence of no collision."
            ),
            (
                "Contact pairs are observational only: no contact message is not proof "
                "of no collision."
            ),
            (
                "Node rate is the mean per-trial rate from tick-message timestamps. "
                "Tick p99 uses nearest-rank; delay summaries use delivered samples and "
                "count values outside the inclusive 40-80 ms range."
            ),
            "",
        ]
    )
    for mode in _MODES:
        if clearance_notes[mode]:
            lines.append(
                f"{mode} clearance unavailable: {'; '.join(sorted(clearance_notes[mode]))}"
            )
    if any(clearance_notes.values()):
        lines.append("")
    (run_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _display(value: float | int | None) -> str:
    return "" if value is None else f"{value:.6g}" if isinstance(value, float) else str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--scenarios",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/m11_scenarios.json",
    )
    args = parser.parse_args()
    scenarios = json.loads(args.scenarios.read_text(encoding="utf-8"))
    summarize_run(args.run_dir, scenarios)


if __name__ == "__main__":
    main()
