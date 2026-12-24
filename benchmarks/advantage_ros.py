"""Reanalyse archived M11 bags without launching ROS nodes or changing evidence."""

import argparse
import csv
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
from itertools import pairwise
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

if __package__:
    from .m11_clearance import WAFFLE_RADIUS_M, min_clearance
    from .m11_summary import MissingWorldTransformError, _map_position, _stamp_ns, _yaw
else:
    from m11_clearance import WAFFLE_RADIUS_M, min_clearance
    from m11_summary import MissingWorldTransformError, _map_position, _stamp_ns, _yaw

Command = tuple[int, tuple[float, float]]
MODES = ("unfiltered", "filtered", "unfiltered-delay", "filtered-delay")
COMMAND_TOPICS = ("/cmd_vel_presafe", "/cmd_vel_safe_predelay", "/cmd_vel_smoothed", "/cmd_vel")
MAX_COMMAND_AGE_NS = 100_000_000
FLAG_WINDOW_NS = 5_000_000
MAX_ODOM_GAP_NS = 200_000_000
MAX_TF_AGE_NS = 1_000_000_000
COMMAND_TOL = 1e-6
STATUS_TOPIC = "/navigate_to_pose/_action/status"


def associate_commands(
    inputs: list[Command], outputs: list[Command]
) -> tuple[dict[int, bool], int]:
    """Compare outputs to the latest unambiguous input on a single recorded-time clock."""
    grouped = defaultdict(set)
    for stamp, command in inputs:
        grouped[stamp].add(command)
    times = sorted(grouped)
    matches = {}
    ambiguous = 0
    for index, (stamp, command) in enumerate(outputs):
        source = bisect_right(times, stamp) - 1
        if source >= 0 and stamp - times[source] <= MAX_COMMAND_AGE_NS:
            proposals = grouped[times[source]]
            if len(proposals) != 1:
                ambiguous += 1
                continue
            proposal = next(iter(proposals))
            matches[index] = any(
                abs(a - b) > COMMAND_TOL for a, b in zip(proposal, command, strict=True)
            )
    return matches, ambiguous


def corroborate_flags(
    outputs: list[int], flags: list[tuple[int, bool]]
) -> tuple[dict[int, bool], int]:
    """Match the nearest flag without reuse; count ties and reuses as ambiguous."""
    ordered = sorted(flags, key=lambda row: row[0])
    times = [stamp for stamp, _ in ordered]
    matches = {}
    used = set()
    ambiguous = 0
    for index, stamp in enumerate(outputs):
        lo = bisect_left(times, stamp - FLAG_WINDOW_NS)
        hi = bisect_right(times, stamp + FLAG_WINDOW_NS)
        candidates = sorted(range(lo, hi), key=lambda i: abs(times[i] - stamp))
        if not candidates:
            continue
        first = candidates[0]
        if first in used or (
            len(candidates) > 1 and abs(times[first] - stamp) == abs(times[candidates[1]] - stamp)
        ):
            ambiguous += 1
            continue
        used.add(first)
        matches[index] = ordered[first][1]
    return matches, ambiguous


def mapped_positions(odometry, transforms, static_transforms) -> tuple[np.ndarray, int]:
    points = []
    stamps = {frame: sorted(row[0] for row in values) for frame, values in transforms.items()}
    for stamp, frame, x, y in odometry:
        if frame != "map" and frame not in static_transforms:
            frame_stamps = stamps.get(frame, [])
            index = bisect_right(frame_stamps, stamp) - 1
            if index < 0 or stamp - frame_stamps[index] > MAX_TF_AGE_NS:
                continue
        try:
            point = _map_position(frame, stamp, x, y, transforms, static_transforms)
        except MissingWorldTransformError:
            continue
        if point is not None and np.isfinite(point).all():
            points.append(point)
    return np.asarray(points, dtype=float).reshape(-1, 2), len(odometry) - len(points)


def goal_window(statuses: list[tuple[int, str, int]]) -> tuple[int, int] | None:
    executing: dict[str, int] = {}
    finished: dict[str, int] = {}
    for tick, goal, status in sorted(statuses):
        if status == 2:  # STATUS_EXECUTING
            executing.setdefault(goal, tick)
        if status == 4:  # STATUS_SUCCEEDED
            finished.setdefault(goal, tick)
    if len(executing) == len(finished) == 1 and executing.keys() == finished.keys():
        start, end = next(iter(executing.values())), next(iter(finished.values()))
        if start < end:
            return start, end
    return None


def covered_window(window: tuple[int, int] | None, stamps: list[int]) -> bool:
    if window is None:
        return False
    start, end = window
    present = sorted(set(stamp for stamp in stamps if start <= stamp <= end))
    return len(present) >= 2 and all(
        following - previous <= MAX_ODOM_GAP_NS
        for previous, following in pairwise([start, *present, end])
    )


def _during(window: tuple[int, int] | None, rows: list) -> list:
    return [row for row in rows if window is not None and window[0] <= row[0] <= window[1]]


@lru_cache(maxsize=256)
def contact_kind(first: str, second: str) -> str:
    if not first or not second:
        return "unclassified"
    return (
        "ground"
        if any("ground_plane" in name.split("::") for name in (first, second))
        else "non_ground"
    )


def _read_bag(bag: Path, mode: str, obstacles: list) -> dict:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    expected = {
        "/odom": "nav_msgs/msg/Odometry",
        "/tf": "tf2_msgs/msg/TFMessage",
        "/tf_static": "tf2_msgs/msg/TFMessage",
        "/intervention": "std_msgs/msg/Bool",
        "/safefilter/delay_s": "std_msgs/msg/Float64",
        STATUS_TOPIC: "action_msgs/msg/GoalStatusArray",
        **dict.fromkeys(COMMAND_TOPICS, "geometry_msgs/msg/Twist"),
    }
    contacts_type = "ros_gz_interfaces/msg/Contacts"
    types = {}
    for info in reader.get_all_topics_and_types():
        if info.name in expected or info.type == contacts_type:
            if info.name in expected and info.type != expected[info.name]:
                raise ValueError(f"{info.name}: unexpected type {info.type}")
            types[info.name] = (get_message(info.type), info.type)
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(types)))
    commands: dict[str, list[Command]] = defaultdict(list)
    flags = []
    delays = []
    statuses = []
    contacts: Counter = Counter()
    contact_messages = 0
    names: set[tuple[str, str]] = set()
    odometry = []
    transforms: dict = defaultdict(list)
    static_transforms = {}
    invalid = 0
    while reader.has_next():
        topic, data, recorded = reader.read_next()
        if topic not in types:
            continue
        message_type, type_name = types[topic]
        msg = deserialize_message(data, message_type)
        if type_name == contacts_type:
            contact_messages += 1
            for entry in msg.contacts:
                one, two = entry.collision1.name, entry.collision2.name
                kind = contact_kind(one, two)
                contacts[kind] += 1
                if kind != "ground":
                    names.add(tuple(sorted((one, two))))
        elif topic in COMMAND_TOPICS:
            if isfinite(msg.linear.x) and isfinite(msg.angular.z):
                commands[topic].append((recorded, (msg.linear.x, msg.angular.z)))
            else:
                invalid += 1
        elif topic == "/intervention":
            flags.append((recorded, msg.data))
        elif topic == STATUS_TOPIC:
            statuses.extend(
                (recorded, bytes(state.goal_info.goal_id.uuid).hex(), state.status)
                for state in msg.status_list
            )
        elif topic == "/safefilter/delay_s":
            if isfinite(msg.data) and msg.data >= 0:
                delays.append((recorded, msg.data * 1000))
            else:
                invalid += 1
        elif topic == "/odom":
            odometry.append(
                (
                    recorded,
                    _stamp_ns(msg.header.stamp),
                    msg.header.frame_id.lstrip("/"),
                    msg.pose.pose.position.x,
                    msg.pose.pose.position.y,
                )
            )
        else:
            for frame in msg.transforms:
                if frame.header.frame_id.lstrip("/") != "map":
                    continue
                child = frame.child_frame_id.lstrip("/")
                translation = frame.transform.translation
                pose = (translation.x, translation.y, _yaw(frame.transform.rotation))
                if topic == "/tf_static":
                    static_transforms[child] = pose
                else:
                    transforms[child].append((_stamp_ns(frame.header.stamp), *pose))

    window = goal_window(statuses)
    active_odom = _during(window, odometry)
    points, unmapped = mapped_positions(
        [row[1:] for row in active_odom], transforms, static_transforms
    )
    partial = min_clearance(points, obstacles, WAFFLE_RADIUS_M) if len(points) else None
    covered = not unmapped and covered_window(window, [row[0] for row in active_odom])
    final = _during(window, commands["/cmd_vel"])
    monitor_inputs = commands["/cmd_vel_smoothed"]
    downstream, downstream_ambiguous = associate_commands(monitor_inputs, final)
    active_delays = [value for _, value in _during(window, delays)]
    row = {
        "window_start_recorded_ns": window[0] if window else None,
        "window_end_recorded_ns": window[1] if window else None,
        "odom_samples": len(active_odom),
        "odom_unmapped": unmapped,
        "clearance_m": partial if covered else None,
        "partial_clearance_m": partial if not covered else None,
        "contact_messages": contact_messages,
        "ground_contact_pairs": contacts["ground"],
        "non_ground_contact_pairs": contacts["non_ground"],
        "unclassified_contact_pairs": contacts["unclassified"],
        "other_contact_names": json.dumps(sorted(names)),
        "delay_samples": len(delays),
        "delay_exceedances": sum(not 40 <= value <= 80 for _, value in delays),
        "delay_max_ms": max((value for _, value in delays), default=None),
        "active_delay_samples": len(active_delays),
        "active_delay_exceedances": sum(not 40 <= value <= 80 for value in active_delays),
        "active_delay_max_ms": max(active_delays, default=None),
        "final_outputs": len(final),
        "monitor_inputs": len(_during(window, monitor_inputs)),
        "downstream_matched": len(downstream),
        "downstream_changed": sum(downstream.values()),
        "downstream_ambiguous": downstream_ambiguous,
        "invalid_measurements": invalid,
    }
    if mode.startswith("filtered"):
        all_outputs = commands[
            "/cmd_vel_safe_predelay" if mode.endswith("-delay") else "/cmd_vel_smoothed"
        ]
        output = _during(window, all_outputs)
        proposals = commands["/cmd_vel_presafe"]
        active_flags = _during(window, flags)
        changes, command_ambiguous = associate_commands(proposals, output)
        aligned, ambiguous = corroborate_flags([stamp for stamp, _ in output], active_flags)
        shared = changes.keys() & aligned.keys()
        row.update(
            proposals=len(_during(window, proposals)),
            filter_outputs=len(output),
            filter_outputs_outside_goal=len(all_outputs) - len(output) if window else None,
            command_matched=len(changes),
            command_changed=sum(changes.values()),
            command_ambiguous=command_ambiguous,
            flags=len(active_flags),
            flags_true=sum(flag for _, flag in active_flags),
            flags_matched=len(aligned),
            flags_ambiguous=ambiguous,
            both_matched=len(shared),
            flag_agreements=sum(changes[i] == aligned[i] for i in shared),
        )
    return row


def _goal_duration(log: Path) -> float | None:
    if not log.is_file():
        return None
    text = log.read_text(encoding="utf-8", errors="replace")
    begin, end = [
        re.findall(r"\[([0-9]+\.[0-9]+)\] \[bt_navigator\]: " + anchor, text)
        for anchor in ("Begin navigating from current location", "Goal succeeded")
    ]
    if len(begin) == len(end) == 1:
        difference = Decimal(end[0]) - Decimal(begin[0])
        if difference > 0:
            return float(difference)
    return None


def _write_rows(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, keys)
        writer.writeheader()
        writer.writerows(rows)


def _observed(rows: list[dict], metric: str) -> list:
    return [row[metric] for row in rows if row.get(metric) is not None]


def analyse(trials: Path, scenarios: list[dict], output: Path) -> None:
    if not trials.is_dir() or not scenarios:
        raise ValueError("the archived trials and scenarios must be present")
    rows = []
    successful = {}
    for scene in scenarios:
        seed = scene["id"]
        for mode in MODES:
            for folder in sorted((trials / f"scenario_{seed:02}" / mode).glob("attempt_*")):
                paths = list(folder.rglob("manifest.json"))
                if len(paths) > 1:
                    raise ValueError(f"multiple manifests under {folder}")
                manifest = json.loads(paths[0].read_text()) if paths else {}
                launcher_path = folder / "result.json"
                launcher = json.loads(launcher_path.read_text()) if launcher_path.is_file() else {}
                if paths and (manifest["config"]["seed"], manifest["config"]["mode"]) != (
                    seed,
                    mode,
                ):
                    raise ValueError(f"mismatched manifest under {folder}")
                succeeded = (
                    manifest.get("outcome") == "succeeded"
                    and manifest.get("goal_status") == 4
                    and launcher.get("outcome") not in ("failed", "crashed", "timeout")
                )
                row = {
                    "scenario": seed,
                    "mode": mode,
                    "attempt": folder.name,
                    "outcome": manifest.get("outcome", "missing"),
                    "launcher_outcome": launcher.get("outcome", "missing"),
                    "error": manifest.get("error") or launcher.get("error"),
                    "goal_time_s": _goal_duration(folder / "launch.log") if succeeded else None,
                }
                bag = paths[0].parent / "bag" if paths else None
                if bag is not None and any(bag.glob("*.mcap")):
                    try:
                        row.update(_read_bag(bag, mode, scene["obstacles"]))
                    except (OSError, RuntimeError, ValueError) as exc:
                        row["measurement_error"] = f"{type(exc).__name__}: {exc}"
                else:
                    row["measurement_error"] = "missing MCAP"
                if succeeded:
                    if (seed, mode) in successful:
                        raise ValueError(f"duplicate success for {seed}/{mode}")
                    successful[seed, mode] = row
                rows.append(row)
    if not rows:
        raise ValueError("no attempts found")
    pairs = []
    for scene in scenarios:
        seed = scene["id"]
        for suffix in ("", "-delay"):
            row = {"scenario": seed, "injected_delay": bool(suffix)}
            for side in ("unfiltered", "filtered"):
                result = successful.get((seed, side + suffix), {})
                for metric in (
                    "attempt",
                    "clearance_m",
                    "partial_clearance_m",
                    "goal_time_s",
                    "odom_unmapped",
                    "measurement_error",
                ):
                    row[f"{side}_{metric}"] = result.get(metric)
            for metric in ("clearance_m", "goal_time_s"):
                a, b = row[f"unfiltered_{metric}"], row[f"filtered_{metric}"]
                row[f"delta_{metric}"] = b - a if a is not None and b is not None else None
            pairs.append(row)
    modes = []
    for mode in MODES:
        attempts = [row for row in rows if row["mode"] == mode]
        complete = [row for (_, observed), row in successful.items() if observed == mode]
        clearances = _observed(complete, "clearance_m")
        durations = _observed(complete, "goal_time_s")
        totals = {
            key: sum(row.get(key) or 0 for row in complete)
            for key in (
                "proposals",
                "filter_outputs",
                "command_matched",
                "command_changed",
                "command_ambiguous",
                "filter_outputs_outside_goal",
                "flags",
                "flags_true",
                "flags_matched",
                "flags_ambiguous",
                "both_matched",
                "flag_agreements",
                "final_outputs",
                "monitor_inputs",
                "downstream_matched",
                "downstream_changed",
                "downstream_ambiguous",
                "odom_samples",
                "odom_unmapped",
                "contact_messages",
                "ground_contact_pairs",
                "non_ground_contact_pairs",
                "unclassified_contact_pairs",
                "delay_samples",
                "delay_exceedances",
                "active_delay_samples",
                "active_delay_exceedances",
                "invalid_measurements",
            )
        }
        modes.append(
            {
                "mode": mode,
                "planned": len(scenarios),
                "attempts": len(attempts),
                "goals": len(complete),
                "failed_attempts": len(attempts) - len(complete),
                "missing_goals": len(scenarios) - len(complete),
                "missing_clearance": len(scenarios) - len(clearances),
                "min_clearance_m": min(clearances, default=None),
                "median_trial_min_clearance_m": median(clearances) if clearances else None,
                "missing_goal_time": len(scenarios) - len(durations),
                "median_goal_time_s": median(durations) if durations else None,
                "missing_goal_window": sum(
                    r.get("window_start_recorded_ns") is None for r in complete
                ),
                "goals_with_measurement_error": sum(
                    bool(r.get("measurement_error")) for r in complete
                ),
                "goals_with_active_final_commands": sum(
                    bool(r.get("final_outputs")) for r in complete
                ),
                "goals_with_active_monitor_input": sum(
                    bool(r.get("monitor_inputs")) for r in complete
                ),
                "goals_with_active_proposals": sum(bool(r.get("proposals")) for r in complete),
                "goals_with_active_filter_commands": sum(
                    bool(r.get("filter_outputs")) for r in complete
                ),
                "goals_with_active_flags": sum(bool(r.get("flags")) for r in complete),
                "goals_with_delay": sum(bool(r.get("delay_samples")) for r in complete),
                "goals_with_active_delay": sum(
                    bool(r.get("active_delay_samples")) for r in complete
                ),
                "goals_with_partial_clearance": sum(
                    r.get("partial_clearance_m") is not None for r in complete
                ),
                "goals_without_contact_messages": sum(
                    not r.get("contact_messages") for r in complete
                ),
                "measured_d3_overlaps": sum(clearance <= 0 for clearance in clearances),
                "delay_max_ms": max(_observed(complete, "delay_max_ms"), default=None),
                "active_delay_max_ms": max(
                    _observed(complete, "active_delay_max_ms"), default=None
                ),
                **totals,
            }
        )
    summary = []
    for delay in (False, True):
        for metric, direction in (("clearance_m", 1), ("goal_time_s", -1)):
            deltas = [
                row[f"delta_{metric}"]
                for row in pairs
                if row["injected_delay"] == delay and row[f"delta_{metric}"] is not None
            ]
            summary.append(
                {
                    "injected_delay": delay,
                    "metric": metric,
                    "pairs": len(deltas),
                    "missing": len(scenarios) - len(deltas),
                    "median_filtered_minus_raw": median(deltas) if deltas else None,
                    "improved": sum(direction * value > 0 for value in deltas),
                    "tied": sum(value == 0 for value in deltas),
                    "worse": sum(direction * value < 0 for value in deltas),
                }
            )
    _write_rows(output / "ros_trials.csv", rows)
    _write_rows(output / "ros_pairs.csv", pairs)
    _write_rows(output / "ros_modes.csv", modes)
    _write_rows(output / "ros_deltas.csv", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, default=Path("configs/m11_scenarios.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    analyse(args.trials, json.loads(args.scenarios.read_text()), args.output)


if __name__ == "__main__":
    main()
