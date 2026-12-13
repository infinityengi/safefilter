import subprocess
import sys
from time import monotonic

import numpy as np
import pytest

from safefilter.models.track import Track
from safefilter.types import FilterMode, FilterResult, FloatArray, ReasonCode


def test_wrapper_package_import_does_not_load_gymnasium() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import safefilter.wrappers as wrappers; "
            "assert 'SafeGymWrapper' in wrappers.__all__; "
            "assert 'gymnasium' not in sys.modules",
        ],
        check=True,
    )


def test_filtered_and_baseline_steps_share_schema() -> None:
    pytest.importorskip("gymnasium")
    from gymnasium.wrappers import TimeLimit

    from safefilter.sim import DynamicFialaVehicleEnv
    from safefilter.wrappers import SafeGymWrapper

    theta = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    track = Track(np.column_stack((30 * np.cos(theta), 30 * np.sin(theta), np.full((64, 2), 5))))
    expected = FilterResult(
        np.array([-1000.0, 0.1125]),
        FilterMode.NOMINAL,
        ReasonCode.OK,
        True,
        1.0,
        0,
        0.0,
        0.0,
        1.0,
        np.zeros((2, 6)),
        np.zeros((2, 2)),
    )
    before_reset = monotonic()
    initial = np.array([*track.frenet_to_cartesian(3.0, 0.5, 0.1), 5.0, 0.2, 0.1, 0.0])

    class Stub:
        def reset(self, x0: FloatArray) -> None:
            np.testing.assert_allclose(x0, [3.0, 0.5, 0.1, 5.0, 0.2, 0.1], atol=1e-8)

        def filter(
            self, x_hat: FloatArray, u_plan: FloatArray, t_meas: float, context: dict[str, object]
        ) -> FilterResult:
            np.testing.assert_allclose(x_hat, [3.0, 0.5, 0.1, 5.0, 0.2, 0.1], atol=1e-8)
            np.testing.assert_allclose(u_plan, [2500.0, -0.225])
            assert before_reset <= t_meas <= monotonic()
            assert context["track"] is track
            return expected

    wrapped = SafeGymWrapper(TimeLimit(DynamicFialaVehicleEnv(track), max_episode_steps=1), Stub())
    baseline = SafeGymWrapper(DynamicFialaVehicleEnv(track))
    for env in (wrapped, baseline):
        env.reset(seed=7, options={"initial_state": initial})
    action = np.array([0.5, -0.5], dtype=np.float32)
    obs, _, terminated, truncated, info = wrapped.step(action)
    raw_obs, _, _, _, raw_info = baseline.step(action)
    assert not terminated
    assert truncated
    np.testing.assert_allclose(obs[5:7], [0.25, -0.2])
    np.testing.assert_allclose(raw_obs[5:7], [-0.5, 0.5])
    assert info["filter"] is expected
    assert info.keys() == raw_info.keys()
    result = raw_info["filter"]
    assert isinstance(result, FilterResult)
    assert not result.intervened
    assert result.solver_status == -1
    np.testing.assert_allclose(result.u_safe, [2500.0, -0.225])
