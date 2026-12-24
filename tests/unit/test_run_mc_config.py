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
