"""Send one repeatable Nav2 goal and retain its MCAP and outcome, even on failure."""

import argparse
import json
import os
import platform
import subprocess
from collections.abc import Callable
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from signal import SIGINT
from tempfile import mkdtemp
from time import monotonic

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--spawn", nargs=2, type=float, required=True)
    parser.add_argument("--goal", nargs=2, type=float, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    for name in ("action", "navigator-state", "initial-pose", "localization"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("ready-topics", "record-topics"):
        parser.add_argument(f"--{name}", nargs="+", required=True)
    args = parser.parse_args()
    if not all(map(isfinite, [*args.spawn, *args.goal, args.timeout])) or args.timeout <= 0:
        parser.error("coordinates must be finite and timeout must be positive and finite")
    return args


def _navigate(node: Node, recorder: subprocess.Popen[bytes], args: argparse.Namespace) -> int:
    def wait_for(ready: Callable[[], bool], deadline: float, description: str) -> None:
        while not ready():
            if recorder.poll() is not None:
                raise RuntimeError(f"MCAP recorder exited early with status {recorder.returncode}")
            if monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {description}")
            rclpy.spin_once(node, timeout_sec=0.1)

    action = ActionClient(node, NavigateToPose, args.action)
    lifecycle = node.create_client(GetState, args.navigator_state)
    initial_pub = node.create_publisher(PoseWithCovarianceStamped, args.initial_pose, 1)
    localized = False

    def mark_localized(_msg: PoseWithCovarianceStamped) -> None:
        nonlocal localized
        localized = True

    node.create_subscription(PoseWithCovarianceStamped, args.localization, mark_localized, 1)

    initial = PoseWithCovarianceStamped()
    initial.header.frame_id = "map"
    initial.pose.pose.position.x, initial.pose.pose.position.y = args.spawn
    initial.pose.pose.orientation.w = 1.0
    initial.pose.covariance[0] = initial.pose.covariance[7] = 0.25
    initial.pose.covariance[35] = 0.0685
    startup_deadline = monotonic() + 120.0

    def recording_ready() -> bool:
        return all(
            any(
                endpoint.node_name == "rosbag2_recorder"
                for endpoint in node.get_subscriptions_info_by_topic(topic)
            )
            for topic in args.ready_topics
        )

    wait_for(recording_ready, startup_deadline, "MCAP subscriptions on the command chain")
    next_initial = 0.0

    def localization_ready() -> bool:
        nonlocal next_initial
        now = monotonic()
        if not localized and now >= next_initial:
            initial.header.stamp = node.get_clock().now().to_msg()
            initial_pub.publish(initial)
            next_initial = now + 1.0
        return localized

    wait_for(localization_ready, startup_deadline, "AMCL initial pose")
    wait_for(
        lambda: action.server_is_ready() and lifecycle.service_is_ready(),
        startup_deadline,
        "Nav2",
    )
    while True:
        state = lifecycle.call_async(GetState.Request())
        wait_for(state.done, startup_deadline, "navigator lifecycle state")
        if state.result().current_state.id == State.PRIMARY_STATE_ACTIVE:
            break
        if monotonic() >= startup_deadline:
            raise TimeoutError("Timed out waiting for the navigator to activate")
        rclpy.spin_once(node, timeout_sec=0.1)

    pose = PoseStamped()
    pose.header.frame_id = "map"
    pose.header.stamp = node.get_clock().now().to_msg()
    pose.pose.position.x, pose.pose.position.y = args.goal
    pose.pose.orientation.w = 1.0
    deadline = monotonic() + args.timeout
    sent = action.send_goal_async(NavigateToPose.Goal(pose=pose))
    wait_for(sent.done, deadline, "goal acceptance")
    goal = sent.result()
    if not goal.accepted:
        raise RuntimeError("Nav2 rejected the trial goal")
    result = goal.get_result_async()
    try:
        wait_for(result.done, deadline, "navigation result")
    except TimeoutError:
        canceled = goal.cancel_goal_async()
        wait_for(canceled.done, monotonic() + 5.0, "goal cancellation")
        raise
    return int(result.result().status)


def _finish_bag(recorder: subprocess.Popen[bytes], bag: Path) -> None:
    if recorder.poll() is None:
        recorder.send_signal(SIGINT)
    try:
        returncode = recorder.wait(timeout=10)
    except subprocess.TimeoutExpired as exc:
        recorder.kill()
        recorder.wait()
        raise RuntimeError("MCAP recorder did not stop cleanly") from exc
    if returncode or not (bag / "metadata.yaml").is_file() or not any(bag.glob("*.mcap")):
        raise RuntimeError(f"MCAP recording did not finalize (recorder exit {returncode})")


def _safefilter_provenance() -> dict[str, str | None]:
    import safefilter

    return {
        "safefilter": version("safefilter"),
        "safefilter_runner_import_version": safefilter.__version__,
        "safefilter_runner_import_path": safefilter.__file__,
    }


def main() -> None:
    """Run the trial and exit nonzero if navigation or recording fails."""
    args = _arguments()
    runs = Path(args.runs_dir)
    runs.mkdir(parents=True, exist_ok=True)
    trial = Path(mkdtemp(prefix=f"tb3-{args.mode}-seed{args.seed}-", dir=runs))
    bag = trial / "bag"
    manifest_path = trial / "manifest.json"
    manifest = {
        "git_sha": os.environ.get("SAFEFILTER_GIT_SHA") or None,
        "versions": {
            "python": platform.python_version(),
            "ros_distro": os.environ.get("ROS_DISTRO"),
            **_safefilter_provenance(),
        },
        "config": vars(args),
    }

    def record_manifest(outcome: str, **details: object) -> None:
        manifest_path.write_text(
            json.dumps({**manifest, "outcome": outcome, **details}, indent=2) + "\n"
        )

    record_manifest("started")
    print(f"Trial evidence: {trial}", flush=True)
    try:
        rclpy.init(args=[])
        try:
            node = Node("trial_runner", parameter_overrides=[Parameter("use_sim_time", value=True)])
            try:
                with subprocess.Popen(
                    [
                        "ros2",
                        "bag",
                        "record",
                        "-s",
                        "mcap",
                        "-o",
                        str(bag),
                        "--use-sim-time",
                        "--include-hidden-topics",
                        "--disable-keyboard-controls",
                        "--topics",
                        *args.record_topics,
                    ],
                    start_new_session=True,
                ) as recorder:
                    try:
                        status = _navigate(node, recorder, args)
                    finally:
                        _finish_bag(recorder, bag)
            finally:
                node.destroy_node()
        finally:
            rclpy.try_shutdown()
    except (Exception, KeyboardInterrupt) as exc:
        record_manifest("failed", error=str(exc) or type(exc).__name__)
        raise

    success = status == GoalStatus.STATUS_SUCCEEDED
    record_manifest("succeeded" if success else "failed", goal_status=status)
    if not success:
        raise SystemExit(f"Nav2 finished with goal status {status}")


if __name__ == "__main__":
    main()
