import numpy as np
import pytest

import safefilter
from safefilter import FilterConfig, FilterMode


def test_public_api_importable() -> None:
    assert safefilter.__version__
    assert {"SafetyFilter", "FilterConfig", "FilterResult"} <= set(safefilter.__all__)


def test_core_import_does_not_pull_heavy_optional_deps() -> None:
    import subprocess
    import sys

    code = (
        "import sys, safefilter; "
        "heavy = ('torch', 'gymnasium', 'rclpy', 'stable_baselines3'); "
        "bad = [m for m in heavy if m in sys.modules]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_nonuniform_time_grid_matches_build_plan_default() -> None:
    cfg = FilterConfig()
    steps = cfg.time_steps
    assert steps.shape == (30,)
    np.testing.assert_allclose(steps[:15], 0.02)
    np.testing.assert_allclose(steps[15:], 0.06)
    assert cfg.horizon_s == pytest.approx(1.2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizon": 0},
        {"n_fine": 31},
        {"dt_fine": 0.0},
        {"certainty_threshold": 1.5},
        {"confidence_level": 1.0},
        {"deadline_s": 0.0},
        {"passthrough_tol": -1.0},
    ],
)
def test_config_rejects_invalid_values(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must"):
        FilterConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["dt_fine", "dt_coarse", "deadline_s", "passthrough_tol"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_config_rejects_nonfinite_timing_and_tolerance(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        FilterConfig(**{field: value})  # type: ignore[arg-type]


def test_mode_values_equal_backup_tiers() -> None:
    assert [m.value for m in FilterMode] == [0, 1, 2, 3]
