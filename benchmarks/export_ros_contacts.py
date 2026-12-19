"""Export observed contact events from a ROS MCAP trial."""

import argparse
import csv
from pathlib import Path


def write_csv(samples: list[tuple[int, str, str, str]], output: Path) -> None:
    """Write observed contact pairs without overwriting existing evidence."""
    if not samples or any(
        timestamp < 0 or not topic or not collision1 or not collision2
        for timestamp, topic, collision1, collision2 in samples
    ):
        raise ValueError("contact events must be present and have valid names")
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("recorded_ns", "topic", "collision1", "collision2"))
        writer.writerows(samples)


def _read_bag(path: Path) -> list[tuple[int, str, str, str]]:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from ros_gz_interfaces.msg import Contacts

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    topics = {
        info.name
        for info in reader.get_all_topics_and_types()
        if info.type == "ros_gz_interfaces/msg/Contacts"
    }
    samples = []
    while reader.has_next():
        topic, data, timestamp = reader.read_next()
        if topic in topics:
            msg = deserialize_message(data, Contacts)
            samples.extend(
                (timestamp, topic, contact.collision1.name, contact.collision2.name)
                for contact in msg.contacts
            )
    return samples


def main() -> None:
    """Export observed contact pairs, not collision-free assertions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_csv(_read_bag(args.bag), args.output)


if __name__ == "__main__":
    main()
