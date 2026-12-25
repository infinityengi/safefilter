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
    lag = {"steer_lag_s": 0.05, "steer_rate_max": 0.6, "lateral_margin_rate": 0.2}
    cfg = _mpc_config(OmegaConf.create({**base, **lag}))
    assert (cfg.steer_lag_s, cfg.steer_rate_max, cfg.lateral_margin_rate) == (0.05, 0.6, 0.2)
