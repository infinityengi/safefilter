"""Reanalyse archived M11 bags without launching ROS nodes or changing evidence."""

import argparse
import csv
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from decimal import Decimal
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
COMMAND_TOL = 1e-6


def associate_commands(inputs: list[Command], outputs: list[Command]) -> dict[int, bool]:
    """Compare outputs to the last fresh input on a single recorded-time clock."""
    ordered = sorted(inputs, key=lambda row: row[0])
    times = [stamp for stamp, _ in ordered]
    matches = {}
    for index, (stamp, command) in enumerate(outputs):
        source = bisect_right(times, stamp) - 1
        if source >= 0 and stamp - times[source] <= MAX_COMMAND_AGE_NS:
            proposal = ordered[source][1]
            matches[index] = any(
                abs(a - b) > COMMAND_TOL for a, b in zip(proposal, command, strict=True)
            )
    return matches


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
    for stamp, frame, x, y in odometry:
        try:
            point = _map_position(frame, stamp, x, y, transforms, static_transforms)
        except MissingWorldTransformError:
            continue
        if point is not None and np.isfinite(point).all():
            points.append(point)
    return np.asarray(points, dtype=float).reshape(-1, 2), len(odometry) - len(points)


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
            if np.isfinite((msg.linear.x, msg.angular.z)).all():
                commands[topic].append((recorded, (msg.linear.x, msg.angular.z)))
            else:
                invalid += 1
        elif topic == "/intervention":
            flags.append((recorded, msg.data))
        elif topic == "/safefilter/delay_s":
            if np.isfinite(msg.data) and msg.data >= 0:
                delays.append(msg.data * 1000)
            else:
                invalid += 1
        elif topic == "/odom":
            odometry.append(
                (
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

    points, unmapped = mapped_positions(odometry, transforms, static_transforms)
    final = commands["/cmd_vel"]
    downstream = associate_commands(commands["/cmd_vel_smoothed"], final)
    row = {
        "odom_samples": len(odometry),
        "odom_unmapped": unmapped,
        "clearance_m": min_clearance(points, obstacles, WAFFLE_RADIUS_M) if len(points) else None,
        "contact_messages": contact_messages,
        "ground_contact_pairs": contacts["ground"],
        "non_ground_contact_pairs": contacts["non_ground"],
        "unclassified_contact_pairs": contacts["unclassified"],
        "other_contact_names": json.dumps(sorted(names)),
        "delay_samples": len(delays),
        "delay_exceedances": sum(not 40 <= value <= 80 for value in delays),
        "delay_max_ms": max(delays, default=None),
        "final_outputs": len(final),
        "downstream_matched": len(downstream),
        "downstream_changed": sum(downstream.values()),
        "invalid_measurements": invalid,
    }
    if mode.startswith("filtered"):
        output = commands[
            "/cmd_vel_safe_predelay" if mode.endswith("-delay") else "/cmd_vel_smoothed"
        ]
        proposals = commands["/cmd_vel_presafe"]
        changes = associate_commands(proposals, output)
        aligned, ambiguous = corroborate_flags([stamp for stamp, _ in output], flags)
        shared = changes.keys() & aligned.keys()
        row.update(
            proposals=len(proposals),
            filter_outputs=len(output),
            command_matched=len(changes),
            command_changed=sum(changes.values()),
            flags=len(flags),
            flags_true=sum(flag for _, flag in flags),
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
                    row.update(_read_bag(bag, mode, scene["obstacles"]))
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
                for metric in ("attempt", "clearance_m", "goal_time_s", "odom_unmapped"):
                    row[f"{side}_{metric}"] = result.get(metric)
            for metric in ("clearance_m", "goal_time_s"):
                a, b = row[f"unfiltered_{metric}"], row[f"filtered_{metric}"]
                row[f"delta_{metric}"] = b - a if a is not None and b is not None else None
            pairs.append(row)
    modes = []
    for mode in MODES:
        attempts = [row for row in rows if row["mode"] == mode]
        complete = [row for (_, observed), row in successful.items() if observed == mode]
        totals = {
            key: sum(row.get(key, 0) for row in complete)
            for key in (
                "proposals",
                "filter_outputs",
                "command_matched",
                "command_changed",
                "flags",
                "flags_true",
                "flags_matched",
                "flags_ambiguous",
                "both_matched",
                "flag_agreements",
                "final_outputs",
                "downstream_matched",
                "downstream_changed",
                "odom_samples",
                "odom_unmapped",
                "contact_messages",
                "ground_contact_pairs",
                "non_ground_contact_pairs",
                "unclassified_contact_pairs",
                "delay_samples",
                "delay_exceedances",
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
                "missing_clearance": len(scenarios)
                - sum(r.get("clearance_m") is not None for r in complete),
                "missing_goal_time": len(scenarios)
                - sum(r["goal_time_s"] is not None for r in complete),
                "goals_without_contact_messages": sum(
                    not r.get("contact_messages") for r in complete
                ),
                "measured_d3_overlaps": sum(
                    r.get("clearance_m") is not None and r["clearance_m"] <= 0 for r in complete
                ),
                "delay_max_ms": max(
                    (r["delay_max_ms"] for r in complete if r.get("delay_max_ms") is not None),
                    default=None,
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
