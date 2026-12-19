from pathlib import Path
from tempfile import TemporaryDirectory

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    TimerAction,
)
from launch.event_handlers import OnProcessExit, OnShutdown
from launch.events import Shutdown
from launch.events.process import ProcessExited
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter, SetRemap
from launch_ros.substitutions import FindPackageShare

_MODES = ("unfiltered", "filtered", "unfiltered-delay", "filtered-delay")


def _include(package: str, launch_file: str, **args: str) -> IncludeLaunchDescription:
    source = PathJoinSubstitution([FindPackageShare(package), "launch", launch_file])
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(source), launch_arguments=args.items()
    )


def _finish(event: ProcessExited, context: LaunchContext) -> list[EmitEvent]:
    if context.is_shutdown:
        return []
    if event.returncode:
        raise RuntimeError(f"Trial runner exited with status {event.returncode}; see its manifest.")
    return [EmitEvent(event=Shutdown(reason="Trial and MCAP recording finished."))]


def _trial(
    context: LaunchContext,
) -> list[GroupAction | RegisterEventHandler | TimerAction | ExecuteProcess]:
    mode = LaunchConfiguration("mode").perform(context)
    spawn_x = LaunchConfiguration("spawn_x").perform(context)
    spawn_y = LaunchConfiguration("spawn_y").perform(context)
    filtered = mode in ("filtered", "filtered-delay")
    delayed = mode.endswith("-delay")
    command_topics = ["/cmd_vel_nav", "/cmd_vel_smoothed", "/cmd_vel"]
    nav2_overrides = [SetParameter(name="enable_stamped_cmd_vel", value=False)]
    if filtered or delayed:
        # Scope the output remap to the smoother; the monitor has the same input name.
        nav2_overrides.append(
            SetRemap(src="velocity_smoother:cmd_vel_smoothed", dst="/cmd_vel_presafe")
        )
        command_topics.append("/cmd_vel_presafe")
    if filtered and delayed:
        command_topics.append("/cmd_vel_safe_predelay")

    contact_topics: list[str] = []
    contact_actions: list[TimerAction | RegisterEventHandler] = []
    simulation_args = {}
    if LaunchConfiguration("record_contacts").perform(context) == "true":
        from safefilter_ros.contact_instrumentation import instrument

        share = Path(get_package_share_directory("nav2_minimal_tb3_sim"))
        directory = TemporaryDirectory(prefix="safefilter_contacts_")
        generated = Path(directory.name)
        contact_topics = instrument(
            share / "urdf" / "gz_waffle.sdf.xacro",
            share / "worlds" / "tb3_sandbox.sdf.xacro",
            generated,
        )
        simulation_args = {
            "robot_sdf": str(generated / "robot.sdf.xacro"),
            "world": str(generated / "world.sdf.xacro"),
        }

        def cleanup(_: LaunchContext) -> list:
            directory.cleanup()
            return []

        contact_actions = [
            TimerAction(
                period=12.0,
                actions=[
                    Node(
                        package="ros_gz_bridge",
                        executable="parameter_bridge",
                        arguments=[
                            f"{topic}@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts"
                            for topic in contact_topics
                        ],
                        parameters=[{"use_sim_time": True}],
                        output="screen",
                    )
                ],
            ),
            RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=cleanup)])),
        ]

    simulation = _include(
        "nav2_bringup",
        "tb3_simulation_launch.py",
        headless=LaunchConfiguration("headless").perform(context),
        use_rviz="False",
        use_sim_time="True",
        use_composition="False",
        x_pose=spawn_x,
        y_pose=spawn_y,
        **simulation_args,
    )
    chain = _include(
        "safefilter_ros",
        "safefilter.launch.py",
        enable_filter=str(filtered),
        inject_delay=str(delayed),
        delay_seed=LaunchConfiguration("seed").perform(context),
        enable_stamped_cmd_vel="false",  # The stock Gazebo bridge accepts Twist.
        use_sim_time="true",
        odom_topic="/odom",
    )
    odom = "/odom"
    action = "/navigate_to_pose"
    localization = "/amcl_pose"
    runner = ExecuteProcess(
        cmd=[
            FindExecutable(name="python3"),
            "-m",
            "safefilter_ros.trial_runner",
            "--mode",
            mode,
            "--seed",
            LaunchConfiguration("seed"),
            "--runs-dir",
            LaunchConfiguration("runs_dir"),
            "--spawn",
            spawn_x,
            spawn_y,
            "--goal",
            LaunchConfiguration("goal_x"),
            LaunchConfiguration("goal_y"),
            "--timeout",
            LaunchConfiguration("trial_timeout"),
            "--action",
            action,
            "--navigator-state",
            "/bt_navigator/get_state",
            "--initial-pose",
            "/initialpose",
            "--localization",
            localization,
            "--ready-topics",
            "/clock",
            odom,
            *command_topics,
            *(["/safefilter/delay_s"] if delayed else []),
            *(["/safefilter/tick_duration_s"] if filtered else []),
            *contact_topics,
            "--record-topics",
            "/clock",
            odom,
            "/initialpose",
            localization,
            "/tf",
            "/tf_static",
            "/scan",
            "/local_costmap/costmap",
            f"{action}/_action/status",
            f"{action}/_action/feedback",
            *command_topics,
            *(
                ["/intervention", "/safefilter/tube", "/safefilter/tick_duration_s"]
                if filtered
                else []
            ),
            *(["/safefilter/delay_s"] if delayed else []),
            *contact_topics,
        ],
        output="screen",
        sigterm_timeout="20",
    )
    return [
        GroupAction([*nav2_overrides, simulation]),
        *contact_actions,
        GroupAction([chain]),
        RegisterEventHandler(OnProcessExit(target_action=runner, on_exit=_finish)),
        runner,
    ]


def generate_launch_description() -> LaunchDescription:
    """Run one headless-by-default TB3 navigation trial and record its evidence."""
    return LaunchDescription(
        [
            DeclareLaunchArgument("mode", default_value="filtered", choices=list(_MODES)),
            DeclareLaunchArgument("headless", default_value="True", choices=["True", "False"]),
            DeclareLaunchArgument("seed", default_value="0"),
            DeclareLaunchArgument("spawn_x", default_value="-2.0"),
            DeclareLaunchArgument("spawn_y", default_value="-0.5"),
            DeclareLaunchArgument("goal_x", default_value="1.0"),
            DeclareLaunchArgument("goal_y", default_value="-0.5"),
            DeclareLaunchArgument("runs_dir", default_value="runs"),
            DeclareLaunchArgument("trial_timeout", default_value="120.0"),
            DeclareLaunchArgument(
                "record_contacts", default_value="false", choices=["true", "false"]
            ),
            OpaqueFunction(function=_trial),
        ]
    )
