from pathlib import Path

import pytest

rosbag2_py = pytest.importorskip("rosbag2_py")
pytest.importorskip("rclpy")
pytest.importorskip("ros_gz_interfaces")

from rclpy.serialization import serialize_message  # noqa: E402
from ros_gz_interfaces.msg import Contact, Contacts  # noqa: E402


def test_export_reads_each_contact_pair(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import export_ros_contacts

    bag = tmp_path / "bag"
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    topic = "/world/default/model/robot/link/base/sensor/contact/contact"
    writer.create_topic(
        rosbag2_py.TopicMetadata(
            id=0, name=topic, type="ros_gz_interfaces/msg/Contacts", serialization_format="cdr"
        )
    )
    first, second = Contact(), Contact()
    first.collision1.name, first.collision2.name = "robot::base", "obstacle::collision"
    second.collision1.name, second.collision2.name = "robot::wheel", "ground::collision"
    writer.write(topic, serialize_message(Contacts(contacts=[first, second])), 123)
    del writer

    assert export_ros_contacts._read_bag(bag) == [
        (123, topic, "robot::base", "obstacle::collision"),
        (123, topic, "robot::wheel", "ground::collision"),
    ]
