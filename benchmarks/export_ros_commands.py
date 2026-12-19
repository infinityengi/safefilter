"""Export observed command messages from a ROS MCAP trial."""

import argparse
import csv
from math import isfinite
from pathlib import Path

_TOPICS = {
    "/cmd_vel",
    "/cmd_vel_nav",
    "/cmd_vel_smoothed",
    "/cmd_vel_presafe",
    "/cmd_vel_presafe_delayed",
    "/cmd_vel_safe_predelay",
}


def write_csv(samples: list[tuple[int, str, int | None, float, float]], output: Path) -> None:
    """Write observed commands without overwriting existing evidence."""
    if not samples or any(
        recorded < 0
        or topic not in _TOPICS
        or (header is not None and header < 0)
        or not isfinite(linear)
        or not isfinite(angular)
        for recorded, topic, header, linear, angular in samples
    ):
        raise ValueError("command samples must be present and valid")
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("recorded_ns", "topic", "header_ns", "linear_x", "angular_z"))
        writer.writerows(samples)


def _read_bag(path: Path) -> list[tuple[int, str, int | None, float, float]]:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    types = {}
    for info in reader.get_all_topics_and_types():
        if info.name in _TOPICS:
            if info.type not in ("geometry_msgs/msg/Twist", "geometry_msgs/msg/TwistStamped"):
                raise ValueError(f"{info.name} must contain Twist or TwistStamped")
            types[info.name] = (get_message(info.type), info.type.endswith("TwistStamped"))
    samples = []
    while reader.has_next():
        topic, data, recorded = reader.read_next()
        if topic not in types:
            continue
        msg_type, stamped = types[topic]
        msg = deserialize_message(data, msg_type)
        twist = msg.twist if stamped else msg
        header = (
            msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec if stamped else None
        )
        samples.append((recorded, topic, header, twist.linear.x, twist.angular.z))
    return samples


def main() -> None:
    """Read an MCAP bag and export its observed commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_csv(_read_bag(args.bag), args.output)


if __name__ == "__main__":
    main()
