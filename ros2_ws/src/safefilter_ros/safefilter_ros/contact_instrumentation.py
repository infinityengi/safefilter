"""Generate opt-in Gazebo contact sensor configuration."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

ET.register_namespace("xacro", "http://www.ros.org/wiki/xacro")


def instrument(robot: Path, world: Path, output: Path) -> list[str]:
    """Create instrumented copies and return one Gazebo topic per collision."""
    robot_tree = ET.parse(robot)
    world_tree = ET.parse(world)
    model = robot_tree.getroot().find("model")
    world_element = world_tree.getroot().find("world")
    if model is None or world_element is None:
        raise ValueError("robot and world must contain a model and world")
    world_name, model_name = world_element.get("name", ""), model.get("name", "")
    if not all(re.fullmatch(r"[A-Za-z0-9_]+", n) for n in (world_name, model_name)):
        raise ValueError("robot and world must have valid names")
    if model.findall(".//model") or model.findall(".//include"):
        raise ValueError("nested robot models are not supported for contact coverage")

    collision_count = len(model.findall(".//collision"))
    topics: list[str] = []
    for link in model.findall("link"):
        for collision in link.findall("collision"):
            link_name, collision_name = link.get("name", ""), collision.get("name", "")
            if not all(re.fullmatch(r"[A-Za-z0-9_]+", n) for n in (link_name, collision_name)):
                raise ValueError("robot links and collisions must have valid names")
            sensor_name = f"sf_contact_{collision_name}"
            if any(sensor.get("name") == sensor_name for sensor in link.findall("sensor")):
                raise ValueError(f"duplicate sensor name: {sensor_name}")
            topic = (
                f"/world/{world_name}/model/{model_name}/link/{link_name}/sensor/"
                f"{sensor_name}/contact"
            )
            if topic in topics:
                raise ValueError(f"duplicate collision topic: {topic}")
            topics.append(topic)
            sensor = ET.SubElement(link, "sensor", {"name": sensor_name, "type": "contact"})
            ET.SubElement(sensor, "always_on").text = "true"
            ET.SubElement(sensor, "update_rate").text = "100"
            contact = ET.SubElement(sensor, "contact")
            ET.SubElement(contact, "collision").text = collision_name
    if not topics:
        raise ValueError("robot model must contain collisions")
    if collision_count != len(topics):
        raise ValueError("unsupported collision layout")
    if not any(
        p.get("name") == "gz::sim::systems::Contact" for p in world_element.findall("plugin")
    ):
        ET.SubElement(
            world_element,
            "plugin",
            {"filename": "gz-sim-contact-system", "name": "gz::sim::systems::Contact"},
        )
    robot_tree.write(output / "robot.sdf.xacro", encoding="utf-8", xml_declaration=True)
    world_tree.write(output / "world.sdf.xacro", encoding="utf-8", xml_declaration=True)
    return topics
