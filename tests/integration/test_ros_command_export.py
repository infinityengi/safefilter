from pathlib import Path

import pytest

rosbag2_py = pytest.importorskip("rosbag2_py")
pytest.importorskip("rclpy")

from geometry_msgs.msg import Twist, TwistStamped  # noqa: E402
from rclpy.serialization import serialize_message  # noqa: E402


def test_export_reads_both_ros_command_types(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import export_ros_commands

    bag = tmp_path / "bag"
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    for name, message_type in (
        ("/cmd_vel", "geometry_msgs/msg/Twist"),
        ("/cmd_vel_smoothed", "geometry_msgs/msg/TwistStamped"),
    ):
        writer.create_topic(
            rosbag2_py.TopicMetadata(id=0, name=name, type=message_type, serialization_format="cdr")
        )
    plain = Twist()
    plain.linear.x = 0.2
    stamped = TwistStamped()
    stamped.header.stamp.sec = 2
    stamped.header.stamp.nanosec = 3
    stamped.twist.angular.z = -0.5
    writer.write("/cmd_vel", serialize_message(plain), 100)
    writer.write("/cmd_vel_smoothed", serialize_message(stamped), 200)
    del writer

    assert export_ros_commands._read_bag(bag) == [
        (100, "/cmd_vel", None, 0.2, 0.0),
        (200, "/cmd_vel_smoothed", 2_000_000_003, 0.0, -0.5),
    ]
