# safefilter

![Replay of unfiltered SAC vs. safefilter on Spielberg](docs/assets/hero_spielberg.gif)

[![CI](https://github.com/infinityengi/safefilter/actions/workflows/ci.yml/badge.svg)](https://github.com/infinityengi/safefilter/actions/workflows/ci.yml)
[![Docs](https://github.com/infinityengi/safefilter/actions/workflows/docs.yml/badge.svg)](https://infinityengi.github.io/safefilter/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)

**Uncertainty-aware predictive safety filter.** `safefilter` wraps any planner — an RL policy, a Nav2 controller, or a scripted driver — and modifies its proposed control input as little as possible so state and input constraints hold under model mismatch, loop latency, and state-estimation uncertainty. It solves the Wabersich–Zeilinger predictive safety filter OCP with code-generated C via **acados** (SQP-RTI + HPIPM), tightening per-stage corridor bounds from a conformal-calibrated residual ensemble, measured actuation delay, and EKF covariance, backed by a logged fallback supervisor (`NOMINAL -> BACKUP_TAIL -> TERMINAL -> STOP`). Across 3,940 simulated racing episodes on CLAIX-23, full `safefilter` (`M_full_quad`) cuts boundary violations to **1/50 (2.0%)** on Spielberg, **0/50 (0.0%)** on held-out Hockenheim, and **1/300 (0.33%)** on the 300-episode robustness suite while unfiltered SAC and ECBF-QP violate **100%** of episodes.

## Install

`acados` and ROS 2 Jazzy run inside the pinned Docker environment; the pure-Python library and CasADi backend run directly on the host.

```bash
# Full stack (Ubuntu 24.04 + acados v0.6.1 + benchmark dependencies)
make docker-build
make verify

# Fast host development (CasADi backend, no acados required)
uv sync --extra dev
make verify-host

# Or install the library directly from GitHub
pip install "git+https://github.com/infinityengi/safefilter.git"
```

## Quick example (host, CasADi backend)

```python
from time import monotonic
import numpy as np
from safefilter import FilterConfig, SafetyFilter
from safefilter.backup import PENDULUM_TERMINAL_SET, PendulumLQR
from safefilter.constraints import BoxConstraints
from safefilter.models import Pendulum
from safefilter.solvers import CasadiSolverBackend

cfg = FilterConfig(horizon=50, n_fine=50, dt_fine=0.02, deadline_s=1.0)
model = Pendulum()
box = BoxConstraints(
    np.array([-np.pi / 2, -15.0]), np.deg2rad([190.0, 859.4]), np.array([-0.7]), np.array([0.7])
)
sf = SafetyFilter(
    model,
    CasadiSolverBackend(model, box, PENDULUM_TERMINAL_SET, cfg),
    PendulumLQR(model),
    config=cfg,
)
sf.reset(np.zeros(2))
res = sf.filter(np.array([np.deg2rad(175.0), 3.0]), np.array([0.7]), monotonic())
print(res.u_safe, res.mode, res.intervened, f"{res.solve_time_s * 1e3:.2f} ms")
# example output: [-0.13216206] 0 True ~80 ms
```

## Benchmark results (CLAIX-23)

Evaluated with a frozen 500k-step SAC driver (`seed_1`, `50/50` unfiltered violations) on 500 Hz Fiala single-track dynamics with randomised friction, steering lag, sensor noise, and actuation delay. Full 13-variant tables, Clopper–Pearson 95% CIs, Holm-adjusted McNemar tests, and failure taxonomy are in [`docs/results.md`](docs/results.md).

| Variant | Spielberg (`50` eps)<br>Viol. / Progress / Solve p50 | Hockenheim (`50` eps)<br>Viol. / Progress / Solve p50 | Shock (`mu=0.4` + 2 s GNSS outage, `30` eps)<br>Viol. / Progress / Solve p50 |
|---|---|---|---|
| **`M_full_quad`** (full PSF, quad.) | **1/50** `2.00%` / `8.058 m/s` / `9.19 ms` | **0/50** `0.00%` / `8.888 m/s` / `9.35 ms` | **6/30** `20.00%` / `4.023 m/s` / `4.34 ms` |
| **`M_full_mink`** (full PSF, Mink.) | **1/50** `2.00%` / `8.129 m/s` / `9.31 ms` | **2/50** `4.00%` / `8.938 m/s` / `9.28 ms` | **2/30** `6.67%` / `4.124 m/s` / `4.63 ms` |
| **`B2_nominal_psf`** (no tightening) | **1/50** `2.00%` / `8.134 m/s` / `8.92 ms` | **0/50** `0.00%` / `8.803 m/s` / `9.40 ms` | **5/30** `16.67%` / `4.230 m/s` / `4.66 ms` |
| **`B4_oracle_mpc`** (exact plant, 0 delay) | **0/50** `0.00%` / `8.119 m/s` / `2.41 ms` | **0/50** `0.00%` / `8.104 m/s` / `2.44 ms` | **3/30** `10.00%` / `4.827 m/s` / `2.83 ms` |
| **`B3_tube_mpc`** (const.-margin tube) | **32/50** `64.00%` / `0.443 m/s` / `3.05 ms` | **17/50** `34.00%` / `0.403 m/s` / `2.97 ms` | **21/30** `70.00%` / `0.423 m/s` / `2.95 ms` |
| **`B1_ecbf_qp`** (ECBF-QP) | **50/50** `100.00%` / `0.409 m/s` / `0.19 ms` | **50/50** `100.00%` / `-0.516 m/s` / `0.19 ms` | **30/30** `100.00%` / `0.639 m/s` / `0.21 ms` |
| **`B0_no_filter`** (unfiltered SAC) | **50/50** `100.00%` / `8.004 m/s` / `—` | **50/50** `100.00%` / `1.958 m/s` / `—` | **30/30** `100.00%` / `5.373 m/s` / `—` |

On the 300-episode `m8_evidence` suite (2,000 steps/episode on Spielberg), `M_full_quad` recorded **1/300** (`0.33%`, 95% CI `[0.01%, 1.84%]`), solve `p50` `9.43 ms` (`p99` `21.87 ms`), and total `filter()` `p50` `20.66 ms`.

## Architecture

![safefilter architecture: planner and estimator feed SafetyFilter.filter (delay compensation, ensemble, tightening, acados solver, backup supervisor), which sends u_safe to the plant](docs/assets/architecture.svg)

1. **Delay compensation:** replays buffered commands over the measured/estimated actuation delay.
2. **Residual ensemble + certainty gate:** 5-member MLP exported to pure NumPy (no `torch` in the control loop) with split-conformal calibration (`0.952` joint Bonferroni coverage) and a UPSi-style certainty gate.
3. **Per-stage constraint tightening:** combines learned residual spread, residual latency margin, and propagated EKF covariance into per-stage corridor bounds.
4. **acados SQP-RTI solver + backup supervisor:** warm-starts and shifts the nominal OCP; on solver failure, deadline miss, or low certainty, falls back through `BACKUP_TAIL -> TERMINAL -> STOP`.

## One-command demos

```bash
# Pendulum PSF reproduction inside Docker (acados SQP)
make bench ARGS="examples/pendulum_psf.py"

# Smoke evaluation suites inside Docker
make bench ARGS="benchmarks/run_mc.py experiment=m7_smoke"
make bench ARGS="benchmarks/run_mc.py experiment=baselines_smoke"
make bench ARGS="benchmarks/run_mc.py experiment=final_smoke"

# Interactive Colab tutorial (CasADi backend, no acados required)
# See notebooks/01_safety_filter_from_scratch.ipynb
```

## Figures

| Track traces (`spielberg`) | Violations vs. interventions |
|---|---|
| ![Paired track traces on Spielberg](docs/assets/fig1_track.svg) | ![Violations vs. interventions with 95% CIs](docs/assets/violations_vs_interventions_spielberg.svg) |

| Solver and total filter timing | Residual ensemble calibration |
|---|---|
| ![Filter timing breakdown and solve CDF](docs/assets/fig5_timing.svg) | ![Residual ensemble Bonferroni reliability curve](docs/assets/ensemble_reliability.svg) |

![Replay of unfiltered SAC vs. safefilter under compounding wet hairpin and GNSS outage](docs/assets/hero_shock.gif)

## Limitations

- **Compounding wet + GNSS tunnel shock:** on the `shock` suite (`mu=0.4` hairpin + 2 s GNSS outage), `M_full_quad` violated `6/30` episodes (`20.00%`), whereas `M_full_mink` (`2/30`) and `B4_oracle_mpc` (`3/30`) violated fewer; five of the six `M_full_quad` breaches occurred inside `s = 1389–1400 m`.
- **Wall-time overhead outside the solver:** `M_full_quad` acados solve `p50` is `9.19–9.43 ms`, but total `SafetyFilter.filter()` `p50` is `20.66–20.89 ms` (vs. `8.97–9.47 ms` for `B2_nominal_psf`) because ensemble rollout and tightening run in pure Python/NumPy (`~11.5 ms`).
- **Ensemble OOD detection:** out-of-distribution AUROC (`0.5728` Hockenheim, `0.2141` Nuerburgring, `0.0751` wet) is below the `0.70` target gate; ensemble spread is strictly additive/conservative and never relaxes constraints.
- **Standstill EKF-noise drift:** the sole `M_full_quad` Spielberg violation (`episode_0022`) occurred after safely entering `STOP` near `n = -4.945 m`, where EKF velocity noise (`vx_hat`) interacting with `5000 N/(m/s)` standstill damping caused slow Brownian drift across `-5.00 m` after ~40 s.

## Roadmap / not yet done

- **Demo 2 (M11 ROS 2 Jazzy + Nav2):** `safefilter_node` and launch watchdog tests pass, while 30–120 Gazebo Harmonic trials remain to be executed.
- **Deliverables (M12):** 6-page IEEEtran paper, 9-slide deck, ≤ 90 s video, and top-to-bottom Google Colab verification of `notebooks/01_safety_filter_from_scratch.ipynb`.
- **Performance:** Cython/C++ vectorization of the per-step ensemble rollout and tightening path to bring total `filter()` latency closer to the ~9 ms solver `p50`.
- **Milestone sign-off:** all cards are at `agent-done` or `awaiting-compute` in [`docs/roadmap/STATUS.md`](docs/roadmap/STATUS.md) pending user sign-off to `done`.

## Claims policy

Only the nominal predictive safety filter with an exact model and invariant terminal set carries a recursive feasibility theorem. All learned, tightened, and delayed configurations are evaluated empirically with Clopper–Pearson / bootstrap confidence bounds and paired statistical tests. Demos are **safe in simulation under stated assumptions**, not a safety certification. See [`docs/design/spec.md`](docs/design/spec.md#12-claims-policy-what-we-may-say).

## Citation

If you use `safefilter`, please cite [`CITATION.cff`](CITATION.cff) and the foundational methods it builds on (see [`docs/design/spec.md`](docs/design/spec.md#15-key-references-reading-order)):

- Wabersich & Zeilinger (2021), *A predictive safety filter for learning-based control of constrained nonlinear dynamical systems* ([arXiv:1812.05506](https://arxiv.org/abs/1812.05506))
- Frauenknecht, Kesper, Mayfrank, Hose & Trimpe (RLC 2026), *Uncertainty-Aware Predictive Safety Filters for Probabilistic Neural Network Dynamics* ([arXiv:2604.26836](https://arxiv.org/abs/2604.26836))
- Kalaria, Lin & Dolan — delay handling ([arXiv:2109.07101](https://arxiv.org/abs/2109.07101))
- Verschueren et al. (2022), *acados — a modular open-source framework for fast embedded optimal control*

## Licence

MIT ([`LICENSE`](LICENSE)). Track data from [TUMFTM/racetrack-database](https://github.com/TUMFTM/racetrack-database) (LGPL-3.0) is downloaded at runtime and never redistributed in this repository.
