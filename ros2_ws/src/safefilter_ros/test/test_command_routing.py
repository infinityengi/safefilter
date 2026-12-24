from pathlib import Path

import pytest
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


@pytest.mark.parametrize(
    ("filtering", "delay", "expected"),
    [
        (False, False, {}),
        (
            True,
            False,
            {"safefilter_node": ("/cmd_vel_presafe", "/cmd_vel_smoothed")},
        ),
        (
            False,
            True,
            {"delay_injector": ("/cmd_vel_presafe", "/cmd_vel_smoothed")},
        ),
        (
            True,
            True,
            {
                "safefilter_node": ("/cmd_vel_presafe", "/cmd_vel_safe_predelay"),
                "delay_injector": ("/cmd_vel_safe_predelay", "/cmd_vel_smoothed"),
            },
        ),
    ],
)
def test_command_routes(filtering, delay, expected):
    """Check the command graph after launch substitutions are evaluated."""
    share = Path(get_package_share_directory("safefilter_ros"))
    source = PythonLaunchDescriptionSource(str(share / "launch" / "safefilter.launch.py"))
    context = LaunchContext()
    context.launch_configurations.update(enable_filter=str(filtering), inject_delay=str(delay))
    description = source.get_launch_description(context)
    routes = {}
    for action in description.entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
        elif isinstance(action, Node) and action.condition.evaluate(context):
            action._perform_substitutions(context)
            remaps = dict(action.expanded_remapping_rules)
            if action.node_executable == "safefilter_node":
                routes[action.node_executable] = remaps["~/cmd_in"], remaps["~/cmd_out"]
            else:
                routes[action.node_executable] = remaps["~/input"], remaps["~/output"]
    assert routes == expected
