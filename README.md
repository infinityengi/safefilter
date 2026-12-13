# safefilter

**Uncertainty-aware predictive safety filter.** Wraps any planner — an RL policy, a Nav2
controller, a scripted driver — and changes its proposed action as little as possible so
that hard state and input constraints keep holding despite model error, loop latency and
state-estimation uncertainty.

```python
from safefilter import SafetyFilter

sf = SafetyFilter(model, solver, backup, tightening=[...])
r = sf.filter(x_hat, u_plan, t_meas, P_est)
print(r.u_safe, r.mode, r.intervened, r.margins, r.solve_time_s)
```

> **Status: pre-alpha (milestone M0 — toolchain).** The API above is the target; see
> [`docs/roadmap/STATUS.md`](docs/roadmap/STATUS.md) for what is implemented.

## What it does

![safefilter architecture: planner and estimator feed SafetyFilter.filter (delay compensation, ensemble, tightening, acados solver, backup supervisor), which sends u_safe to the plant](docs/assets/architecture.svg)

- Solves the Wabersich–Zeilinger predictive safety filter with **acados** (SQP-RTI +
  HPIPM, code-generated C) at 50–100 Hz.
- Tightens constraints per prediction stage from three separately measured, separately
  switchable sources: a calibrated **probabilistic ensemble** (with a UPSi-style
  certainty gate), measured **latency**, and **state-estimator covariance**.
- Falls back through a logged state machine: shifted backup plan → terminal controller →
  stop.

## Demos (planned)

1. **Racing:** an aggressive SAC driver on the TUMFTM Spielberg circuit, unfiltered vs
   nominal PSF vs tightened PSF, under randomised friction, latency and noise.
2. **ROS 2 Jazzy + Nav2:** `safefilter_node` between Nav2's velocity smoother and the
   Collision Monitor on a simulated TurtleBot3.

## Quick start

```bash
make docker-build     # Ubuntu 24.04 + acados v0.6.1 (several minutes the first time)
make verify           # lint + types + all tests, inside Docker
uv sync --extra dev   # optional fast host loop (no acados)
make verify-host
```

Full setup, the daily loop and how to drive coding agents through the milestones:
[`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md). Design:
[`docs/design/spec.md`](docs/design/spec.md).

## Claims policy

Only the nominal filter (exact model, invariant terminal set) carries a recursive
feasibility guarantee. Everything learned or heuristic is reported as empirical evidence
with confidence bounds. Demos are "safe in simulation under stated assumptions", not a
safety certification.

## Licence

MIT. Track data from [TUMFTM/racetrack-database](https://github.com/TUMFTM/racetrack-database)
(LGPL-3.0) is downloaded at runtime and never redistributed in this repository.
