# M4 — Evaluation harness

**Goal:** a deterministic experiment runner that every later milestone uses: gymnasium
environment, `SafeGymWrapper`, Hydra configs, per-step logging to Parquet, run manifests.

**Prerequisites:** M1, M2.
**Context:** spec §3 (logger), §11 (evaluation protocol, reproducibility), §12 (config system).

## Files
- `src/safefilter/sim/racing_env.py`: `DynamicFialaVehicleEnv` (gymnasium 1.x, imported
  lazily), observation per spec §9, `info` includes violation flags
- `src/safefilter/wrappers/safe_gym.py`: `SafeGymWrapper(env, filter)` puts `FilterResult`
  into `info`
- `src/safefilter/logging.py`: preallocated `StepRecord` ring buffer → Parquet; `RunManifest`
  (git SHA, dirty flag, resolved config, `uv.lock` hash, seeds, acados version, host)
- `benchmarks/run_mc.py` (Hydra entry point), `configs/{env,filter,policy,experiment}/*.yaml`
- A scripted overspeed Pure Pursuit driver (`benchmarks/drivers.py`) so the harness works
  before RL exists
- Racing nominal PSF: `src/safefilter/models/frenet_bicycle.py`,
  `src/safefilter/constraints/corridor.py`, `src/safefilter/backup/centreline_brake.py`,
  and `src/safefilter/solvers/casadi_racing_backend.py`
- Racing PSF tests: `tests/unit/test_frenet_bicycle.py`, `tests/unit/test_corridor.py`,
  `tests/unit/test_centreline_brake.py`, and `tests/integration/test_racing_psf_casadi.py`
- tests: `tests/regression/test_determinism.py`, unit tests for logger + manifest

## Agent gate
- [x] `make verify-host` (146 passed, 9 skipped)
- [x] `uv run --extra bench --extra rl python benchmarks/run_mc.py experiment=smoke`
  (1.581 s and 1.584 s wall time; limit 2 min)
- [x] `uv run --extra bench --extra rl pytest tests/regression/test_determinism.py`
  (1 passed)
- [x] Same seeds twice → **byte-identical Parquet hashes** for all 4 step files
  (timing files excluded; guide M4)
- [x] Manifest written next to every Parquet file (8/8, including timing files)

## Evidence gate
n/a → `agent-done`.

## Pitfalls
- Parquet determinism: fix the column order, write no wall-clock timestamps into data columns
  (keep them in the manifest), use the same pyarrow version and compression.
- Timing columns (solve time) are inherently non-deterministic: store them in a separate
  file, or exclude them from the hash.
- Spawn per-episode seeds with `np.random.SeedSequence(master).spawn(n)`.
