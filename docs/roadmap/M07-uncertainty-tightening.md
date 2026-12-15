# M7 — Uncertainty-aware tightening (L0 → L3)

**Goal:** margins from the ensemble (aleatoric tube) and the certainty gate inside the
filter; show fewer violations than the nominal PSF under model mismatch.

**Prerequisites:** M3, M5, M6.
**Context:** spec §1.2 (claims table), §7 (tightening), §8, §11.

## Files
- `src/safefilter/tightening/{schedules.py,covariance.py,ensemble_tube.py,combine.py}`
  (L0 constant, L1 geometric ε_i, L2 covariance tube, L3 certainty gate)
- `src/safefilter/solvers/acados_backend.py`: per-stage margin parameters
- tests: `tests/property/test_tightening.py` (Hypothesis): margins monotone in covariance,
  Minkowski ≥ quadrature, zero covariance ⇒ zero margin, cap at 85 % half-width

## Agent gate
```bash
make verify
make test ARGS="tests/integration/test_tightening_smoke.py -m acados"
make bench ARGS="benchmarks/run_mc.py experiment=m7_smoke"
```
Property tests pass; with tightening on, the smoke run shows margins > 0 and no solver failures
caused by tightening.

Agent gate passed 2026-12-15, job 20261215-020927-71204. `make verify`: 335 passed, 19 skipped; tightening smoke: 3 passed. `{"variant": "B2_nominal_psf", "episodes": 10, "steps": 80, "margin_min_m": 0.0, "margin_mean_m": 0.0, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`; `{"variant": "L0", "episodes": 10, "steps": 80, "margin_min_m": 0.03, "margin_mean_m": 0.02999999999999999, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`; `{"variant": "L1", "episodes": 10, "steps": 80, "margin_min_m": 0.9306060813955312, "margin_mean_m": 0.9306060813955301, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`; `{"variant": "L2L3", "episodes": 10, "steps": 80, "margin_min_m": 0.0016239757239228769, "margin_mean_m": 0.003150319787419604, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`. Ensemble SHA-256: `add651ab7a50aac98278561153cd5b8ddfcb35b2e5a7b5b1fb05b69a4bb2958c`. Evidence gate (workstation shock suite) needs the frozen SAC (M5) and the full ensemble (M6).

## Evidence gate (workstation)
Spielberg shock suite + μ randomisation: nominal PSF (B2) vs L2+L3 (paired seeds):
- fewer out-of-distribution violations than nominal, **McNemar p < 0.05**
- intervention cost and lap-time loss reported (median [IQR])
- certainty-threshold sweep ξ ∈ {0.35, 0.5, 0.7, 0.9}
- **minimum demo** (spec §16.1): `docs/assets/hero.gif` (unfiltered vs filtered on one
  Spielberg corner) and the violations-vs-interventions plot, both generated from the run
  logs. These go into the README as the first visible result.

## Pitfalls
Epistemic Σ̂ drives **only** the certainty gate (no double counting). Margins are computed
along the **shifted previous plan**, outside the OCP. Never say "guaranteed" for L2/L3.
