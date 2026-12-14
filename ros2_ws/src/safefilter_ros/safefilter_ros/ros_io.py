"""Shared velocity message and parameter adapters."""

from collections.abc import Sequence
from math import atan2
from typing import TypeVar

import rclpy
from geometry_msgs.msg import Quaternion, Twist, TwistStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

Velocity = Twist | TwistStamped
T = TypeVar("T", bool, int, float)


def parameter(node: Node, name: str, default: T, description: str) -> T:
    """Declare and read a typed, startup-only parameter."""
    value = node.declare_parameter(
        name, default, ParameterDescriptor(description=description, read_only=True)
    ).value
    if not isinstance(value, type(default)):
        raise ValueError(f"{name} must have type {type(default).__name__}")
    return value


def yaw(q: Quaternion) -> float:
    """Extract planar yaw from a unit quaternion."""
    return atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def spin(node_type: type[Node], args: Sequence[str] | None) -> None:
    """Run a node and clean up on either Ctrl-C or context shutdown."""
    rclpy.init(args=args)
    try:
        node = node_type()
        try:
            rclpy.spin(node)
        finally:
            node.destroy_node()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()
