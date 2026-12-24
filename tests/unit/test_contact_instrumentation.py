import xml.etree.ElementTree as ET
from pathlib import Path

import pytest


@pytest.fixture
def instrumentation(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "ros2_ws" / "src" / "safefilter_ros"))
    from safefilter_ros import contact_instrumentation

    return contact_instrumentation


def test_instruments_each_robot_collision_and_world(tmp_path, instrumentation) -> None:
    robot = tmp_path / "robot.xml"
    world = tmp_path / "world.xml"
    robot.write_text(
        '<sdf><model name="robot"><link name="body">'
        '<collision name="base"/><collision name="lidar"/>'
        '</link><link name="wheel"><collision name="rim"/></link></model></sdf>'
    )
    world.write_text('<sdf><world name="default"/></sdf>')
    result = tmp_path / "generated"
    result.mkdir()

    topics = instrumentation.instrument(robot, world, result)

    assert topics == [
        "/world/default/model/robot/link/body/sensor/sf_contact_base/contact",
        "/world/default/model/robot/link/body/sensor/sf_contact_lidar/contact",
        "/world/default/model/robot/link/wheel/sensor/sf_contact_rim/contact",
    ]
    root = ET.parse(result / "robot.sdf.xacro").getroot()
    sensors = root.findall("./model/link/sensor")
    assert [sensor.findtext("./contact/collision") for sensor in sensors] == [
        "base",
        "lidar",
        "rim",
    ]
    assert [sensor.get("name") for sensor in sensors] == [
        "sf_contact_base",
        "sf_contact_lidar",
        "sf_contact_rim",
    ]
    assert all(sensor.get("type") == "contact" for sensor in sensors)
    world_root = ET.parse(result / "world.sdf.xacro").getroot()
    plugin = world_root.find("./world/plugin")
    assert plugin is not None
    assert plugin.get("name") == "gz::sim::systems::Contact"


def test_instrumentation_preserves_xacro_namespace(tmp_path, instrumentation) -> None:
    robot, world = tmp_path / "robot.xml", tmp_path / "world.xml"
    robot.write_text(
        '<sdf xmlns:xacro="http://www.ros.org/wiki/xacro">'
        '<xacro:arg name="namespace" default=""/>'
        '<model name="robot"><link name="body"><collision name="base"/></link></model></sdf>'
    )
    world.write_text('<sdf><world name="default"/></sdf>')
    instrumentation.instrument(robot, world, tmp_path)
    assert "<xacro:arg" in (tmp_path / "robot.sdf.xacro").read_text()


@pytest.mark.parametrize(
    "model",
    [
        '<model name="robot"><link name="body"><collision/></link></model>',
        '<model name="robot"><link name="body"/></model>',
        '<model name="robot"><link name="bad/name"><collision name="c"/></link></model>',
        '<model name="robot"><link name="body"><collision name="base"/>'
        '<sensor name="sf_contact_base" type="imu"/></link></model>',
    ],
)
def test_instrumentation_rejects_incomplete_coverage(tmp_path, instrumentation, model) -> None:
    robot, world = tmp_path / "robot.xml", tmp_path / "world.xml"
    robot.write_text(f"<sdf>{model}</sdf>")
    world.write_text('<sdf><world name="default"/></sdf>')
    with pytest.raises(ValueError, match=r"robot|sensor"):
        instrumentation.instrument(robot, world, tmp_path)
