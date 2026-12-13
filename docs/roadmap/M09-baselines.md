# M9 — Baselines

**Goal:** fair comparison methods on the identical harness: exponential CBF-QP (B1),
constant-margin tube MPC (B3), oracle MPC (B4).

**Prerequisites:** M4 (and M1 for the acados backend).
**Context:** spec §11.1 (variants), §14.

## Files
`src/safefilter/baselines/{ecbf_qp.py,tube_mpc.py,oracle.py}`, configs in
`configs/filter/`, unit tests (CBF-QP keeps a 1-D toy safe; tube margin constant).

## Agent gate
```bash
make verify
uv run --extra bench python benchmarks/run_mc.py experiment=baselines_smoke
```
Same harness, **same seeds**, same log schema for every baseline (guide M9).

## Evidence gate
Runs as part of M12's full sweep.

## Pitfalls
Tune baselines honestly (document their parameters). Write the CBF-QP from scratch (spec
§11.5); do-mpc and safe-control-gym are references to compare with, not dependencies.
The CBF-QP uses relative-degree-2 exponential CBFs on the corridor constraint.
