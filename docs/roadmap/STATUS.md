# Roadmap status

The **only** place milestone status lives. Agents: read this first, work on the first
card whose prerequisites are at least `agent-done`, and update its row when you finish.
For complete CLAIX-23 run provenance and full tables see [Benchmark results](../results.md).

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
| M5 | [RL driver](M05-rl-driver.md) | 4 | M2, M4 | awaiting-compute | SAC smoke (seed 0): 20,000 timesteps; checkpoint SHA-256 `604cec1fa28f0f57c6a06644b07346e394dedc8480421b5b986786fa691348a4`; mean progress 53.123756179448264 → 81.40313699946944 m/episode (first/last 8 episodes); RL: 12 passed, 1 skipped; unfiltered harness: 0/2 violations (0%). **CLAIX (`6622693`/`6622694`, 2026-12-17):** 3 seeds × 500k steps trained; all 3 seeds 50/50 unfiltered violations; `seed_1` (6.217 m/s) pinned (`e0435598...`). |
| M6 | [Ensemble](M06-ensemble.md) | 3 | M2, M4 | awaiting-compute | Agent gate: 20,000 transitions, 5 epochs; NumPy-vs-torch max abs error 8.673617379884035e-18; synthetic marginal coverage 94.975 %, 95.075 %, 94.865 %; single-thread median inference 0.342644 ms. **CLAIX (`6642778`, 2026-12-17):** 80 epochs (`weights.npz` `d03dcfd1...`); joint Bonferroni coverage `0.952` (target `[0.935, 0.965]`); OOD AUROC `0.573` Hockenheim / `0.214` Nuerburgring / `0.075` wet flagged in [results](../results.md). |
| M7 | [Uncertainty tightening](M07-uncertainty-tightening.md) | 2/3 | M3, M5, M6 | awaiting-compute | Agent gate: `make verify`: 335 passed, 19 skipped; tightening smoke: 3 passed. `{"variant": "B2_nominal_psf", "episodes": 10, "steps": 80, "margin_min_m": 0.0, "margin_mean_m": 0.0, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`; `{"variant": "L0", "episodes": 10, "steps": 80, "margin_min_m": 0.03, "margin_mean_m": 0.02999999999999999, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`; `{"variant": "L1", "episodes": 10, "steps": 80, "margin_min_m": 0.9306060813955312, "margin_mean_m": 0.9306060813955301, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`; `{"variant": "L2L3", "episodes": 10, "steps": 80, "margin_min_m": 0.0016239757239228769, "margin_mean_m": 0.003150319787419604, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`. Ensemble SHA-256: `add651ab7a50aac98278561153cd5b8ddfcb35b2e5a7b5b1fb05b69a4bb2958c`. **CLAIX shock sweep (`6688395`/`6665307`, 2026-12-18):** see M12 & [results](../results.md). |
| M8 | [Latency + estimator tightening](M08-latency-estimator-tightening.md) | 3 | M7 | awaiting-compute | Agent gate exited 0 (`make verify`: 386 passed, 19 skipped). Each smoke variant ran 10 episodes (80 steps) with finite margins and 0 solver failures, nonzero-status steps, non-nominal steps, or violations. Results (`margin_min_m`, `margin_mean_m`, `step_time_p50_ms`): `L2L3` (0.0016164547800784496, 0.00315476444466582, 10.62189499498345); `M_full_quad` (0.030901236390105863, 0.05525780664712626, 14.912005484802648); `M_full_mink` (0.030901236390105863, 0.05533066214794199, 14.958648011088371); `A2_no_lat` (0.030901236390105863, 0.05525759998284611, 14.963470021029934); `A3_no_est` (0.0016181636893623716, 0.0031571737207247595, 14.487400971120223). **CLAIX (`6647517` `m8_evidence` + `6688396` `covariance_misscaling`):** 300×7=2,100 eps (`1/300 = 0.33%`, p50 `9.06–9.43 ms`) and 50×3=150 eps (`1/50` vs `2/50` at 2×/0.5× cov). See [results](../results.md). |
| M9 | [Baselines](M09-baselines.md) | 2 | M4 | agent-done | `make verify`: 168 passed, 15 skipped. Smoke: 5 variants (B0–B4), 2 shared episode seeds per variant (master seed 42), 10 episodes with matching schemas. Evidence gate ran in M12's full CLAIX sweep (D42 `B3` acados, compiled `B4`). |
| M10 | [Packaging + docs](M10-packaging-docs.md) | 6 | M1 | awaiting-compute | Agent gate exited 0: sdist and wheel built; the installed wheel printed `0.0.1`, matching `pyproject.toml`; docs built without warnings. User evidence pending: run the notebooks top to bottom in Colab and verify deployment to GitHub Pages after push. |
| M11 | [ROS 2 node](M11-ros2-node.md) | 5 | M1 | awaiting-compute | Agent gate passed: colcon 4 tests, 0 errors/failures/skips; max watchdog latency after timeout 8.31 ms (odometry), 18.95 ms (command). Workstation evidence pending: 120 Gazebo runs across four modes. |
| M12 | [Final experiments + video](M12-final-experiments.md) | 4/6 | M8, M9, M10, M11 | awaiting-compute | Agent gate exited 0 (`make verify`: 392 passed, 19 skipped). `final_smoke`: 13 variants × 2 episodes (16 steps per variant); each of the 12 filtered variants had 0 solver failures, 0 nonzero-status steps, and 0 non-nominal steps. B0 is unfiltered and reported status `-1` on all 16 steps. **CLAIX Demo 1 sweep complete (`530.24 core-h` `c23ms`, D43):** Spielberg `M_full_quad` 1/50, Hockenheim 0/50, Shock 6/30 (`M_full_mink` 2/30); figures & GIFs archived; see [results](../results.md). Demo 2 ROS 2 Gazebo trials & video/report still pending for `done`. |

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
| 2026-12-17 | M5 | CLAIX-23 (`c23ms`, `6622693`/`6622694`) | 3 seeds × 500k steps (`9.19` + `1.33` core-h); 50/50 unfiltered viol.; `seed_1` `6.217 m/s` pinned (`e0435598...`) | `$HOME/safefilter_backup/{policies,m5_eval}` / `runs/claix_m5_m6/` |
| 2026-12-17 | M6 | CLAIX-23 (`c23ms`, `6642778`) | 80 epochs (`0.33` core-h); joint Bonferroni cov. `0.952`; `weights.npz` (`d03dcfd1...`); OOD AUROC warnings logged | `$HOME/safefilter_backup/ensemble` / `runs/claix_m5_m6/ensemble/residual/` |
| 2026-12-17 | M7/M8 | CLAIX-23 (`c23ms`, `6647517` `m8_evidence`) | 300 eps × 7 variants (`31.37` core-h); all 7 variants `1/300` (`0.33%`, 95% CI `[0.01%, 1.84%]`), solve p50 `9.06–9.43 ms` | `$HOME/safefilter_backup/runs/m8_evidence_merged` / `runs/claix_batch1_summaries/m8_evidence/` |
| 2026-12-18 | M8/M12 | CLAIX-23 (`c23ms`, `6688396` `covariance_misscaling`) | D43 (`19.21` core-h): `M_full_quad` `1/50` (`2%`), `cov_double` `2/50` (`4%`), `cov_half` `2/50` (`4%`) | `$HOME/safefilter_backup/runs/final_merged/covariance_misscaling` / `runs/claix_d43_summaries/covariance_misscaling/` |
| 2026-12-18 | M9/M12 | CLAIX-23 (`c23ms`, `6688393` + `6662805`/`6665305` `spielberg`) | D43 50×13 eps: `M_full_quad` `1/50`, `M_full_mink` `1/50`, `B2` `1/50`, `B4` `0/50`, `B3` `32/50`, `B0`/`B1` `50/50` | `$HOME/safefilter_backup/runs/final_merged/spielberg` / `runs/claix_d43_summaries/spielberg/` |
| 2026-12-18 | M9/M12 | CLAIX-23 (`c23ms`, `6692167` + `6662806`/`6665306` `hockenheim`) | D43 50×13 eps: `M_full_quad` `0/50`, `B2` `0/50`, `M_full_mink` `2/50`, `B4` `0/50`, `B3` `17/50`, `B0`/`B1` `50/50` | `$HOME/safefilter_backup/runs/final_merged/hockenheim` / `runs/claix_d43_summaries/hockenheim/` |
| 2026-12-18 | M7/M9/M12 | CLAIX-23 (`c23ms`, `6688395` + `6662803`/`6665307` `shock`) | D43 30×13 eps: `M_full_quad` `6/30`, `M_full_mink` `2/30`, `B2` `5/30`, `B4` `3/30`, `B3` `21/30`, `B0`/`B1` `30/30` | `$HOME/safefilter_backup/runs/final_merged/shock` / `runs/claix_d43_summaries/shock/` |
