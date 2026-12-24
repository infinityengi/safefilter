from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
from launch.actions import ExecuteProcess, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions


def _value(context, value) -> str:
    return perform_substitutions(context, normalize_to_list_of_substitutions(value))


def _descendants(actions):
    for action in actions:
        yield action
        if isinstance(action, GroupAction):
            yield from _descendants(action.get_sub_entities())


def test_spawn_is_shared_by_gazebo_and_trial_runner() -> None:
    """The simulator spawn and initial pose must use the same paired scenario."""
    share = Path(get_package_share_directory("safefilter_ros"))
    source = PythonLaunchDescriptionSource(str(share / "launch" / "tb3_trial.launch.py"))
    context = LaunchContext()
    context.launch_configurations.update(
        mode="filtered",
        headless="True",
        seed="7",
        spawn_x="0.63",
        spawn_y="0.46",
        goal_x="-1.53",
        goal_y="0.53",
        runs_dir="runs/test",
        trial_timeout="120.0",
        record_contacts="false",
    )
    description = source.get_launch_description(context)
    opaque = next(entity for entity in description.entities if isinstance(entity, OpaqueFunction))
    actions = list(_descendants(opaque.execute(context)))

    simulation = next(
        action
        for action in actions
        if isinstance(action, IncludeLaunchDescription)
        and "x_pose" in dict(action.launch_arguments)
        and "y_pose" in dict(action.launch_arguments)
    )
    spawn = dict(simulation.launch_arguments)
    assert _value(context, spawn["x_pose"]) == "0.63"
    assert _value(context, spawn["y_pose"]) == "0.46"

    runner = next(action for action in actions if isinstance(action, ExecuteProcess))
    command = [_value(context, substitution) for group in runner.cmd for substitution in group]
    spawn_index = command.index("--spawn")
    assert command[spawn_index + 1 : spawn_index + 3] == ["0.63", "0.46"]
