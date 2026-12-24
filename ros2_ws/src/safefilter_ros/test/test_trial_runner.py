from types import SimpleNamespace

import pytest
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Time
from lifecycle_msgs.msg import State


def test_manifest_distinguishes_loaded_source_from_distribution(monkeypatch) -> None:
    """A source checkout can shadow a different installed distribution."""
    from safefilter_ros import trial_runner

    import safefilter

    monkeypatch.setattr(trial_runner, "version", lambda _: "0.0.1")
    monkeypatch.setattr(safefilter, "__version__", "0.1.0")
    provenance = trial_runner._safefilter_provenance()
    assert provenance["safefilter"] == "0.0.1"
    assert provenance["safefilter_runner_import_version"] == "0.1.0"
    assert provenance["safefilter_runner_import_path"] == safefilter.__file__


def test_initial_pose_precedes_navigator_activation(monkeypatch) -> None:
    """Localization must be initialized before the navigation lifecycle can activate."""
    pytest.importorskip("nav2_msgs")
    from safefilter_ros import trial_runner

    localized = False
    callback = None
    now = 0.0

    def clock():
        nonlocal now
        now += 1.0
        return now

    class Publisher:
        def publish(self, msg):
            nonlocal localized
            localized = True
            callback(msg)

    class Future:
        def __init__(self, value):
            self.value = value

        def done(self):
            return True

        def result(self):
            return self.value

    class Node:
        def create_client(self, *args):
            return SimpleNamespace(
                service_is_ready=lambda: localized,
                call_async=lambda _: Future(
                    SimpleNamespace(current_state=SimpleNamespace(id=State.PRIMARY_STATE_ACTIVE))
                ),
            )

        def create_publisher(self, *args):
            return Publisher()

        def create_subscription(self, _type, _topic, cb, _qos):
            nonlocal callback
            callback = cb

        def get_subscriptions_info_by_topic(self, _topic):
            return [SimpleNamespace(node_name="rosbag2_recorder")]

        def get_clock(self):
            return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: Time()))

    class Action:
        def __init__(self, *args):
            pass

        def server_is_ready(self):
            return localized

        def send_goal_async(self, _goal):
            outcome = Future(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
            return Future(SimpleNamespace(accepted=True, get_result_async=lambda: outcome))

    monkeypatch.setattr(trial_runner, "ActionClient", Action)
    monkeypatch.setattr(trial_runner, "monotonic", clock)
    monkeypatch.setattr(trial_runner.rclpy, "spin_once", lambda *args, **kwargs: None)
    args = SimpleNamespace(
        action="/navigate",
        navigator_state="/state",
        initial_pose="/initialpose",
        localization="/amcl_pose",
        ready_topics=["/initialpose"],
        spawn=[0.0, 0.0],
        goal=[1.0, 0.0],
        timeout=45.0,
    )
    assert trial_runner._navigate(Node(), SimpleNamespace(poll=lambda: None), args) == (
        GoalStatus.STATUS_SUCCEEDED
    )
