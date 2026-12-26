from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.bench


def test_l2l3_certainty_threshold_override_reaches_filter_config(monkeypatch):
    pytest.importorskip("gymnasium")
    monkeypatch.syspath_prepend("benchmarks")
    from omegaconf import OmegaConf
    from run_mc import _mpc_config

    base = {"deadline_s": 1.0, "max_estimate_age_s": 1.0}
    assert _mpc_config(OmegaConf.create(base)).certainty_threshold == 0.35
    for xi in (0.5, 0.7, 0.9):
        cfg = OmegaConf.create({**base, "certainty_threshold": xi})
        assert _mpc_config(cfg).certainty_threshold == xi


def test_steering_lag_is_off_unless_configured(monkeypatch):
    pytest.importorskip("gymnasium")
    monkeypatch.syspath_prepend("benchmarks")
    from omegaconf import OmegaConf
    from run_mc import _mpc_config

    base = {"deadline_s": 1.0, "max_estimate_age_s": 1.0}
    assert _mpc_config(OmegaConf.create(base)).steer_lag_s is None
    assert _mpc_config(OmegaConf.create(base)).lateral_margin_rate == 0.0
    assert _mpc_config(OmegaConf.create(base)).lateral_margin_m is None
    lag = {"steer_lag_s": 0.05, "steer_rate_max": 0.6, "lateral_margin_rate": 0.2}
    cfg = _mpc_config(OmegaConf.create({**base, **lag}))
    assert (cfg.steer_lag_s, cfg.steer_rate_max, cfg.lateral_margin_rate) == (0.05, 0.6, 0.2)
    cfg = _mpc_config(OmegaConf.create({**base, **lag, "lateral_margin_m": 0.3}))
    assert cfg.lateral_margin_m == 0.3
    assert _mpc_config(OmegaConf.create(base)).rear_slip_max is None
    cfg = _mpc_config(OmegaConf.create({**base, **lag, "rear_slip_max": 0.2}))
    assert cfg.rear_slip_max == 0.2


LOW_GRIP = {
    "backend": "acados_racing",
    "planning_friction": 0.65,
    "deadline_s": 1.0,
    "max_estimate_age_s": 1.0,
    "u_lower": [-2500.0, -0.45],
    "u_upper": [3000.0, 0.45],
    "terminal": {
        "v_t_mps": 6.5,
        "n_max_m": 0.5,
        "heading_max_rad": 0.35,
        "mu_min": 0.65,
        "kappa_max": 0.1,
    },
}


def test_planning_friction_reaches_the_solver_and_the_terminal_controller(monkeypatch):
    pytest.importorskip("gymnasium")
    monkeypatch.syspath_prepend("benchmarks")
    import run_mc
    from omegaconf import OmegaConf

    from safefilter.models import DynamicBicycle

    built = {}

    class StopError(Exception):
        pass

    def capture(model, *args):
        built["model"], built["config"] = model, args[-1]
        raise StopError

    brake = run_mc.CentrelineBrake
    monkeypatch.setattr(run_mc, "AcadosRacingBackend", capture)
    capture.margin_count = 2
    monkeypatch.setattr(
        run_mc, "CentrelineBrake", lambda *a, **k: built.setdefault("brake", brake(*a, **k))
    )
    track = SimpleNamespace(curvature=lambda _: 0.0)
    with pytest.raises(StopError):
        run_mc._make_filter(OmegaConf.create(LOW_GRIP), SimpleNamespace(track=track), 1.8)
    x, u = np.array([0.0, 0.0, 0.0, 8.0, -0.4, 1.1]), np.array([-2500.0, 0.15])
    expected = DynamicBicycle(friction=0.65).derivative(x, u)
    np.testing.assert_allclose(built["model"].derivative(x, u)[3:], expected[3:])
    assert built["brake"].friction == 0.65
    # Steering while braking in STOP is only safe with that grip limit.
    assert built["config"].steer_in_stop
    assert built["brake"].rear_slip_max is None


def test_terminal_controller_releases_the_brake_at_the_planned_slip_limit(monkeypatch):
    pytest.importorskip("gymnasium")
    monkeypatch.syspath_prepend("benchmarks")
    import run_mc
    from omegaconf import OmegaConf

    class StopError(Exception):
        pass

    def stop(*args, **kwargs):
        raise StopError(kwargs)

    monkeypatch.setattr(run_mc, "CentrelineBrake", stop)
    track = SimpleNamespace(curvature=lambda _: 0.0)
    lag = {"steer_lag_s": 0.05, "steer_rate_max": 0.6}
    with pytest.raises(StopError) as built:
        run_mc._make_filter(OmegaConf.create(LOW_GRIP | lag), SimpleNamespace(track=track), 1.8)
    assert built.value.args[0]["rear_slip_max"] == 0.1
    assert not run_mc._mpc_config(OmegaConf.create(LOW_GRIP)).steer_in_stop


@pytest.mark.parametrize(
    "unsupported", [{"backend": "tube_mpc"}, {"terminal_kind": "steady_cornering"}]
)
def test_planning_friction_is_rejected_where_it_would_be_ignored(monkeypatch, unsupported):
    pytest.importorskip("gymnasium")
    monkeypatch.syspath_prepend("benchmarks")
    from omegaconf import OmegaConf
    from run_mc import _planning_friction

    assert _planning_friction(OmegaConf.create({"backend": "tube_mpc"})) is None
    with pytest.raises(ValueError, match="planning_friction"):
        _planning_friction(OmegaConf.create({**LOW_GRIP, **unsupported}))
