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
| M5 | [RL driver](M05-rl-driver.md) | 4 | M2, M4 | todo | evidence gate needs workstation |
| M6 | [Ensemble](M06-ensemble.md) | 3 | M2, M4 | todo | evidence gate needs workstation |
| M7 | [Uncertainty tightening](M07-uncertainty-tightening.md) | 2/3 | M3, M5, M6 | todo | |
| M8 | [Latency + estimator tightening](M08-latency-estimator-tightening.md) | 3 | M7 | todo | |
| M9 | [Baselines](M09-baselines.md) | 2 | M4 | agent-done | `make verify`: 168 passed, 15 skipped. Smoke: 5 variants (B0–B4), 2 shared episode seeds per variant (master seed 42), 10 episodes with matching schemas. Evidence gate runs in M12's full sweep. |
| M10 | [Packaging + docs](M10-packaging-docs.md) | 6 | M1 | todo | can start early; finish after M8 |
| M11 | [ROS 2 node](M11-ros2-node.md) | 5 | M1 | todo | needs `make docker-build-ros` |
| M12 | [Final experiments + video](M12-final-experiments.md) | 4/6 | M8, M9, M10, M11 | todo | CLAIX for the full sweep |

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
