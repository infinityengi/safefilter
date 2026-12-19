from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import IfElseSubstitution, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    """Launch the optional filter and command delay in actuator order."""
    args = [
        DeclareLaunchArgument("enable_stamped_cmd_vel", default_value="false"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("enable_filter", default_value="true"),
        DeclareLaunchArgument("inject_delay", default_value="false"),
        DeclareLaunchArgument("delay_seed", default_value="0"),
        DeclareLaunchArgument("odom_topic", default_value="/odometry/filtered"),
        DeclareLaunchArgument(
            "params_file",
            default_value=PathJoinSubstitution(
                [FindPackageShare("safefilter_ros"), "config", "params.yaml"]
            ),
        ),
    ]
    params = [
        LaunchConfiguration("params_file"),
        {
            "enable_stamped_cmd_vel": ParameterValue(
                LaunchConfiguration("enable_stamped_cmd_vel"), value_type=bool
            ),
            "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
        },
    ]
    delay = LaunchConfiguration("inject_delay")
    filtering = LaunchConfiguration("enable_filter")
    input_topic = "/cmd_vel_presafe"
    predelay_topic = "/cmd_vel_safe_predelay"
    output_topic = "/cmd_vel_smoothed"
    return LaunchDescription(
        [
            *args,
            Node(
                package="safefilter_ros",
                executable="delay_injector",
                name="delay_injector",
                condition=IfCondition(delay),
                parameters=[
                    *params,
                    {"seed": ParameterValue(LaunchConfiguration("delay_seed"), value_type=int)},
                ],
                remappings=[
                    ("~/input", IfElseSubstitution(filtering, predelay_topic, input_topic)),
                    ("~/output", output_topic),
                    ("~/delay_s", "/safefilter/delay_s"),
                ],
            ),
            Node(
                package="safefilter_ros",
                executable="safefilter_node",
                name="safefilter_node",
                condition=IfCondition(filtering),
                parameters=params,
                remappings=[
                    ("~/cmd_in", input_topic),
                    ("~/cmd_out", IfElseSubstitution(delay, predelay_topic, output_topic)),
                    ("~/odom", LaunchConfiguration("odom_topic")),
                    ("~/costmap", "/local_costmap/costmap"),
                    ("~/intervention", "/intervention"),
                    ("~/tube", "/safefilter/tube"),
                    ("~/tick_duration_s", "/safefilter/tick_duration_s"),
                ],
            ),
        ]
    )
