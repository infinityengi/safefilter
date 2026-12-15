# Roadmap status

The **only** place milestone status lives. Agents: read this first, work on the first
card whose prerequisites are at least `agent-done`, and update its row when you finish.

**States:** `todo` → `in-progress` → `agent-done` (agent gate passed; no evidence gate) or
`awaiting-compute` (agent gate passed; evidence gate still to run) → `done` (**user only**,
after the evidence gate) · `blocked` (write why in Notes).

| # | Card | Build-plan phase | Prereqs | Status | Notes |
|---|---|---|---|---|---|
| M0 | [Toolchain](M00-toolchain.md) | 1 | — | agent-done | acados v0.6.1 image + minimal example verified locally; CI not yet run on GitHub |
| M1 | [Toy PSF](M01-toy-psf.md) | 2 | M0 | agent-done | make verify-host: 102 passed, 4 skipped (acados, host); Docker: toy PSF 500 feasible starts x 200 steps passed, CasADi-vs-acados agreement passed |
| M2 | [Vehicle model + track](M02-vehicle-and-track.md) | 1 | M0 | agent-done | Track fetch verified 4 files; 31 targeted tests passed; ruff and mypy clean |
| M3 | [Pendulum reproduction](M03-pendulum-reproduction.md) | 2 | M1 | agent-done | Seeds 0–199: 117/200 unfiltered rollouts violated constraints; 0/200 filtered. Safe-policy pass-through passed. |
| M4 | [Evaluation harness](M04-eval-harness.md) | 1/4 | M1, M2 | agent-done | Host: 146 passed, 9 skipped; determinism: 1 passed. Smoke: 1.581 s and 1.584 s wall time; 4/4 step Parquet hashes matched; 8/8 manifests present. |
| M5 | [RL driver](M05-rl-driver.md) | 4 | M2, M4 | awaiting-compute | SAC smoke (seed 0): 20,000 timesteps; checkpoint SHA-256 `604cec1fa28f0f57c6a06644b07346e394dedc8480421b5b986786fa691348a4`; mean progress 53.123756179448264 → 81.40313699946944 m/episode (first/last 8 episodes); RL: 12 passed, 1 skipped; unfiltered harness: 0/2 violations (0%). Evidence gate needs the workstation (3 seeds × 500k timesteps). |
| M6 | [Ensemble](M06-ensemble.md) | 3 | M2, M4 | awaiting-compute | Agent gate: 20,000 transitions, 5 epochs; NumPy-vs-torch max abs error 8.673617379884035e-18; synthetic marginal coverage 94.975 %, 95.075 %, 94.865 %; single-thread median inference 0.342644 ms. Workstation evidence pending: full data, 80 epochs, `eval_ensemble.py`. |
| M7 | [Uncertainty tightening](M07-uncertainty-tightening.md) | 2/3 | M3, M5, M6 | awaiting-compute | Agent gate: `make verify`: 335 passed, 19 skipped; tightening smoke: 3 passed. `{"variant": "B2_nominal_psf", "episodes": 10, "steps": 80, "margin_min_m": 0.0, "margin_mean_m": 0.0, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`; `{"variant": "L0", "episodes": 10, "steps": 80, "margin_min_m": 0.03, "margin_mean_m": 0.02999999999999999, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`; `{"variant": "L1", "episodes": 10, "steps": 80, "margin_min_m": 0.9306060813955312, "margin_mean_m": 0.9306060813955301, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`; `{"variant": "L2L3", "episodes": 10, "steps": 80, "margin_min_m": 0.0016239757239228769, "margin_mean_m": 0.003150319787419604, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`. Ensemble SHA-256: `add651ab7a50aac98278561153cd5b8ddfcb35b2e5a7b5b1fb05b69a4bb2958c`. Evidence gate (workstation shock suite) needs the frozen SAC (M5) and the full ensemble (M6). |
| M8 | [Latency + estimator tightening](M08-latency-estimator-tightening.md) | 3 | M7 | awaiting-compute | Agent gate exited 0 (`make verify`: 386 passed, 19 skipped). Each smoke variant ran 10 episodes (80 steps) with finite margins and 0 solver failures, nonzero-status steps, non-nominal steps, or violations. Results (`margin_min_m`, `margin_mean_m`, `step_time_p50_ms`): `L2L3` (0.0016164547800784496, 0.00315476444466582, 10.62189499498345); `M_full_quad` (0.030901236390105863, 0.05525780664712626, 14.912005484802648); `M_full_mink` (0.030901236390105863, 0.05533066214794199, 14.958648011088371); `A2_no_lat` (0.030901236390105863, 0.05525759998284611, 14.963470021029934); `A3_no_est` (0.0016181636893623716, 0.0031571737207247595, 14.487400971120223). Workstation evidence pending: delayed episodes, covariance mis-scaling, and step timing. |
| M9 | [Baselines](M09-baselines.md) | 2 | M4 | agent-done | `make verify`: 168 passed, 15 skipped. Smoke: 5 variants (B0–B4), 2 shared episode seeds per variant (master seed 42), 10 episodes with matching schemas. Evidence gate runs in M12's full sweep. |
| M10 | [Packaging + docs](M10-packaging-docs.md) | 6 | M1 | awaiting-compute | Agent gate exited 0: sdist and wheel built; the installed wheel printed `0.0.1`, matching `pyproject.toml`; docs built without warnings. User evidence pending: run the notebooks top to bottom in Colab and verify deployment to GitHub Pages after push. |
| M11 | [ROS 2 node](M11-ros2-node.md) | 5 | M1 | awaiting-compute | Agent gate passed: colcon 4 tests, 0 errors/failures/skips; max watchdog latency after timeout 8.31 ms (odometry), 18.95 ms (command). Workstation evidence pending: 120 Gazebo runs across four modes. |
| M12 | [Final experiments + video](M12-final-experiments.md) | 4/6 | M8, M9, M10, M11 | awaiting-compute | Agent gate exited 0 (`make verify`: 392 passed, 19 skipped). `final_smoke`: 13 variants × 2 episodes (16 steps per variant); each of the 12 filtered variants had 0 solver failures, 0 nonzero-status steps, and 0 non-nominal steps. B0 is unfiltered and reported status `-1` on all 16 steps. Full CLAIX evidence sweep pending. |

## Parallel lanes (for `/fleet` or several agent sessions)

After M1 and M2 are `agent-done`, these lanes don't touch the same files:

- **Lane A (core):** M3 → M7 → M8
- **Lane B (learning):** M4 → M5, M6
- **Lane C (baselines):** M9
- **Lane D (ROS):** M11 (only `ros2_ws/` + `docker/`)
- **Lane E (docs):** M10

## Evidence log

Write one line per evidence-gate run: date, card, command, machine, result, run directory.

| Date | Card | Machine | Result | Run dir |
|---|---|---|---|---|
