import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.bench
ROOT = Path(__file__).resolve().parents[2]


def test_lap_suite_resolves_predeclared_budgets() -> None:
    pytest.importorskip("gymnasium")
    from hydra import compose, initialize_config_dir

    from safefilter.sim.racing_env import DynamicFialaVehicleEnv

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name="config", overrides=["experiment=lap_suite"])
    assert DynamicFialaVehicleEnv.control_dt_s == pytest.approx(0.02)
    assert list(cfg.experiment.core_suites) == ["spielberg", "hockenheim"]
    assert sum(cfg.experiment.suites[key].episodes for key in cfg.experiment.core_suites) == (
        cfg.experiment.episodes
    )
    for track, steps in (("spielberg", 56_300), ("hockenheim", 59_700)):
        suite = cfg.experiment.suites[track]
        assert suite.laps == 2
        assert suite.max_steps == steps


@pytest.fixture
def run_lap_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str, int], Path]:
    pytest.importorskip("gymnasium")
    from hydra import compose, initialize_config_dir

    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    monkeypatch.chdir(tmp_path)
    from benchmarks.run_mc import _run_suite

    def run(laps: str, max_steps: int) -> Path:
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
            cfg = compose(
                config_name="config",
                overrides=[
                    "experiment=final_smoke",
                    "experiment.variants=[B0_no_filter]",
                    "experiment.episodes=1",
                    f"experiment.max_steps={max_steps}",
                    f"+experiment.laps={laps}",
                    f"output_root={tmp_path}",
                ],
            )
        _run_suite(cfg)
        return tmp_path / "final_smoke" / "B0_no_filter"

    return run


@pytest.mark.parametrize("laps", ["true", "1.0e307"])
def test_invalid_lap_target_does_not_publish_a_run(
    tmp_path: Path, run_lap_suite: Callable[[str, int], Path], laps: str
) -> None:
    with pytest.raises(ValueError, match=r"experiment\.laps"):
        run_lap_suite(laps, 1)
    assert not (tmp_path / "final_smoke").exists()


@pytest.mark.parametrize("termination", ["completed", "terminated", "truncated", "step_limit"])
def test_lap_result_across_the_track_seam(
    run_lap_suite: Callable[[str, int], Path], monkeypatch: pytest.MonkeyPatch, termination: str
) -> None:
    from safefilter.sim.racing_env import DynamicFialaVehicleEnv

    reset = DynamicFialaVehicleEnv.reset
    step = DynamicFialaVehicleEnv.step

    def near_seam(self, *, seed=None, options=None):
        state = np.array(
            [*self.track.frenet_to_cartesian(self.track.length_m - 0.05, 0.0, 0.0), 5, 0, 0, 0],
            dtype=float,
        )
        return reset(self, seed=seed, options={"initial_state": state})

    def with_stop_flags(self, action):
        obs, reward, _, _, info = step(self, action)
        assert info["frenet_state"][0] < 1  # crossed the seam without a lap-sized jump
        return obs, reward, termination == "terminated", termination == "truncated", info

    monkeypatch.setattr(DynamicFialaVehicleEnv, "reset", near_seam)
    monkeypatch.setattr(DynamicFialaVehicleEnv, "step", with_stop_flags)
    # The synthetic circle's 0.0005 lap target is ~0.16 m: after crossing the
    # seam on step one at ~0.10 m, it is reached only on step two.
    completed = termination == "completed"
    variant = run_lap_suite("0.0005", 2 if completed else 1)
    manifest = json.loads((variant / "episode_0000.manifest.json").read_text())
    assert manifest["resolved_config"]["episode_outcome"] == {
        "completed": completed,
        "termination": termination,
        "lap_time_s": pytest.approx(0.04) if completed else None,
    }
