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
- tests: `tests/regression/test_determinism.py`, unit tests for logger + manifest

## Agent gate
```bash
make verify-host
uv run --extra bench --extra rl python benchmarks/run_mc.py experiment=smoke   # ≤ 2 min
uv run --extra bench --extra rl pytest tests/regression/test_determinism.py
```
- Run the same seeds twice → **byte-identical Parquet hashes** (guide M4)
- manifest written next to every Parquet file

## Evidence gate
n/a → `agent-done`.

## Pitfalls
- Parquet determinism: fix the column order, write no wall-clock timestamps into data columns
  (keep them in the manifest), use the same pyarrow version and compression.
- Timing columns (solve time) are inherently non-deterministic: store them in a separate
  file, or exclude them from the hash.
- Spawn per-episode seeds with `np.random.SeedSequence(master).spawn(n)`.
