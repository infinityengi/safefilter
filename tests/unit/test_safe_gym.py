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


def test_estimation_uses_sim_receipts_and_resets_history() -> None:
    pytest.importorskip("gymnasium")
    from safefilter.sim import DynamicFialaVehicleEnv
    from safefilter.wrappers.safe_gym import RacingEstimation, SafeGymWrapper

    estimates: list[FloatArray] = []
    covariances: list[FloatArray] = []
    replay_steps: list[int] = []

    class Stub:
        def reset(self, x0: FloatArray) -> None:
            assert x0.shape == (6,)

        def filter(
            self,
            x_hat: FloatArray,
            u_plan: FloatArray,
            t_meas: float,
            context: dict[str, object],
            P_est: FloatArray | None = None,
        ) -> FilterResult:
            assert P_est is not None
            assert 0.0 <= monotonic() - t_meas < 1.0
            assert np.min(np.linalg.eigvalsh(P_est)) > 0
            estimates.append(x_hat)
            covariances.append(P_est.copy())
            return FilterResult(
                u_plan,
                FilterMode.NOMINAL,
                ReasonCode.OK,
                False,
                0.0,
                0,
                0.0,
                0.0,
                1.0,
                np.empty((0, 6)),
                np.empty((0, 2)),
            )

    estimation = RacingEstimation()
    estimation.set_replay = lambda _state, jacobians: replay_steps.append(len(jacobians))
    wrapped = SafeGymWrapper(
        DynamicFialaVehicleEnv(), estimation=estimation, estimated_filter=Stub()
    )
    zero_seed, delayed_seed = (
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in np.random.SeedSequence(42).spawn(2)
    )
    _, info = wrapped.reset(seed=delayed_seed)
    assert info["delay_ticks"] == 30
    action = np.array([0.1, 0.0], dtype=np.float32)
    for _ in range(7):
        _, _, _, _, info = wrapped.step(action)
    assert 0.060 <= estimation.tracker.tau_hat_s <= 0.068
    assert replay_steps[-1] > 0
    assert not np.array_equal(estimates[-1], estimates[0])
    assert not np.array_equal(covariances[-1], covariances[0])

    _, info = wrapped.reset(seed=zero_seed)
    assert info["delay_ticks"] == 0
    wrapped.step(action)
    wrapped.step(action)
    assert estimation.tracker.tau_hat_s == estimation.tracker.tau_upper_s == 0.0
    assert replay_steps[-1] == 0
    np.testing.assert_array_equal(covariances[-2], covariances[0])


def test_low_grip_estimator_sees_the_slide() -> None:
    """A grip-0.65 car braking in a hard corner slides; nominal tyres hide most of it (D47)."""
    pytest.importorskip("gymnasium")
    from safefilter.estimation import RacingEKF
    from safefilter.sim import PlantParams, RacingPlant
    from safefilter.wrappers.safe_gym import RacingEstimation

    plant = RacingPlant(PlantParams(friction=0.65))
    errors = []
    for friction in (None, 0.65):
        state = np.array([0.0, 0.0, 0.0, 8.0, 0.0, 0.9, 0.25])
        ekf = RacingEstimation(friction=friction).ekf
        ekf = RacingEKF(ekf._model, state[:6], np.diag(np.square([0.05] * 6)))
        error = 0.0
        for _ in range(30):
            command = np.array([-2500.0, 0.25])
            for _ in range(10):
                state = plant.step(state, command)
            estimate, _ = ekf.step(command, state[[0, 1, 2, 3, 5]])
            error = max(error, abs(estimate[4] - state[4]))
        errors.append(error)
    nominal, low_grip = errors
    assert nominal > 0.3
    assert low_grip < 0.5 * nominal
