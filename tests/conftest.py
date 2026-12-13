"""Shared pytest configuration.

- ``@pytest.mark.acados`` tests are skipped automatically when ``acados_template``
  cannot be imported (e.g. on the host). Run them inside Docker: ``make verify``.
- ``@pytest.mark.slow`` tests are skipped unless ``--runslow`` is given.
- ``@pytest.mark.bench`` tests require the benchmark extra.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--runslow", action="store_true", default=False, help="run slow tests")


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    skip_acados = pytest.mark.skip(reason="acados_template not installed (run in Docker)")
    skip_slow = pytest.mark.skip(reason="slow test: pass --runslow")
    skip_learn = pytest.mark.skip(reason="torch not installed (extra: learn)")
    skip_rl = pytest.mark.skip(reason="gymnasium/stable-baselines3 not installed (extra: rl)")
    skip_bench = pytest.mark.skip(reason="pyarrow/hydra/pandas not installed (extra: bench)")
    has_acados = _has("acados_template")
    has_bench = all(_has(module) for module in ("pyarrow", "hydra", "pandas"))
    run_slow = config.getoption("--runslow")
    for item in items:
        if "acados" in item.keywords and not has_acados:
            item.add_marker(skip_acados)
        if "slow" in item.keywords and not run_slow:
            item.add_marker(skip_slow)
        if "learn" in item.keywords and not _has("torch"):
            item.add_marker(skip_learn)
        if "rl" in item.keywords and not (_has("gymnasium") and _has("stable_baselines3")):
            item.add_marker(skip_rl)
        if "bench" in item.keywords and not has_bench:
            item.add_marker(skip_bench)


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic RNG; tests must never use global numpy random state."""
    return np.random.default_rng(12345)
