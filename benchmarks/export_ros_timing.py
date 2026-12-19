"""Export observed ROS timing measurements from an MCAP trial to CSV."""

import argparse
import csv
from math import isfinite
from pathlib import Path

_TOPICS = {"/safefilter/delay_s", "/safefilter/tick_duration_s"}


def write_csv(samples: list[tuple[int, str, float]], output: Path) -> None:
    """Write observed samples without overwriting an existing file."""
    if not samples or any(
        timestamp < 0 or topic not in _TOPICS or not isfinite(value) or value < 0
        for timestamp, topic, value in samples
    ):
        raise ValueError("timing samples must be present, finite and nonnegative")
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp_ns", "topic", "duration_s"))
        writer.writerows(samples)


def _read_bag(path: Path) -> list[tuple[int, str, float]]:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from std_msgs.msg import Float64

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    for info in reader.get_all_topics_and_types():
        if info.name in _TOPICS and info.type != "std_msgs/msg/Float64":
            raise ValueError(f"{info.name} must contain Float64 timing samples")
    samples = []
    while reader.has_next():
        topic, data, timestamp = reader.read_next()
        if topic in _TOPICS:
            samples.append((timestamp, topic, deserialize_message(data, Float64).data))
    return samples


def main() -> None:
    """Read an MCAP bag and export its timing samples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_csv(_read_bag(args.bag), args.output)


if __name__ == "__main__":
    main()
