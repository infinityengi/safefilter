# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Added an optional steering-lag model to the racing filter (`steer_lag_s`, `steer_rate_max`; off by default, `acados_racing` only). See D46.
- Added `lateral_margin_rate`, a racing back-off that grows with look-ahead time (needs the steering-lag model; zero by default), and raised the force-change weight with that model on so plans ending on the terminal limit converge. See D46.
- Added `planning_friction` to the racing filter configuration (off by default, `acados_racing` only): the solver and estimator use low-grip tyres whose rear grip is shared with the drive or brake force, and `CentrelineBrake` limits steering and braking to the same grip. `DynamicBicycle`, `FrenetBicycle`, `CentrelineBrake` and `RacingEstimation` accept `friction`. See D47.
- Added `steer_in_stop` (off by default; on with `planning_friction`): STOP keeps steering with the terminal controller while the current estimate is fresh and valid, instead of going straight on in a bend. See D48.
- With the steering-lag model on, the racing solver aims 1 cm inside the terminal limits, accepts a dynamics residual of 1e-2 and damps its steps, so fewer solves run out of iterations. See D49.
- Added `lateral_margin_m`, a fixed racing back-off from both track edges (steering-lag model only; 0.6 m there unless set). See D49.
- Added `rear_slip_max`, a limit on planned rear-axle slip (steering-lag model only; 0.1 rad there unless set). While the car itself slips more, the terminal controller drives, and `CentrelineBrake` with `rear_slip_max` does not brake. See D49.
- With the steering-lag model on, `BACKUP_TAIL` replays a stored plan on its own clock. Without it, coarse stages are still replayed too fast. See D49.
- `AcadosRacingBackend` stops iterating before the filter deadline and returns status 7, so the backup acts in the same step instead of after a late solve. No effect while the deadline is not reached. See D50.
- Recorded a 1,000-car simulation check of the 18 ms deadline: 0 bad drives and 0.33% of steps over 20 ms (longest 80 ms, so not a hard real-time guarantee). Published configurations are unchanged. See D50.
- Recorded a 1,000-car simulation check of the steering-lag options: 0 bad drives, against 3 of 896 with the previous version (difference not significant). The deadline was not enforced, and published configurations are unchanged. See D49.
- Added episode replay, lap-target measurement, and hard-infeasibility counts that distinguish solver statuses 4 and 9 from other failures.
- Added a repeatable Gazebo sweep with manifest-based retries limited to pre-goal timeouts, signed clearance measurements, and timing and delay summaries.
- Added the simulation report, slides, demo reel, and owner CLAIX runbook. Historical racing numbers remain separate from results reproduced locally.
- Added verified CLAIX results (M7, M8, two-lap Spielberg and Hockenheim, failure replays) and `benchmarks/claix_evidence.py`, which rebuilds them from the bundle. The full filter violated in 5/100 Spielberg and 91/100 Hockenheim episodes, and the M7, M8 and most M12 targets were missed.

### Fixed

- Keep planned but missing seeds adverse when summaries are loaded from cached JSON or Parquet.
- Apply deadline decisions to the full filter call and keep emergency STOP commands distinct from terminal feedback.
- Inject ROS simulation actuator delay after filtering in the filtered-delay mode.

## [0.1.0] - 2026-12-18

### Added

- **M10 packaging and documentation:** wheel/sdist build without `acados` at import time, Zensical documentation site with `mkdocstrings` API reference, `CITATION.cff`, and Colab-ready CasADi tutorial notebook.
- **M12 evaluation suite, statistics, and figures:** 13-variant `final` / `final_smoke` configs, paired statistical analysis (`benchmarks/stats.py` with Clopper–Pearson CIs, McNemar, Wilcoxon, bootstrap, and Holm correction), figure and animation generators (`benchmarks/make_figures.py`, `benchmarks/make_media.py`), Slurm/Apptainer cluster sweep tooling (`slurm/`), and full CLAIX-23 benchmark report (`docs/results.md`).
- **D42 (`B3_tube_mpc` & `B4_oracle_mpc`):** added `AcadosRacingBackend` support to `TubeMpc` and compiled CasADi C code generation (`expand=False`, `gcc -O1`) to `OracleMpc`.

### Fixed

- **D43 (`CentrelineBrake`):** replaced zero-drag coasting below `vx <= 0` with overdamped bidirectional damping (`5000 N/(m/s)`) to prevent reverse creep under actuation delay during `STOP` mode, reducing `M_full_quad` violations from `8/50` to `1/50` on Spielberg, `3/50` to `0/50` on Hockenheim, and `24/30` to `6/30` on shock.

### Earlier milestones

- M0: Toolchain with the pinned acados v0.6.1 image and a minimal example.
- M1: Toy predictive safety filter.
- M2: Vehicle model and track support.
- M3: Pendulum reproduction.
- M4: Evaluation harness.
- M5: SAC racing driver.
- M6: Ensemble with NumPy inference.
- M7: Uncertainty tightening.
- M8: Latency and estimator tightening.
- M9: Baseline variants for evaluation.
- M11: ROS 2 node with odometry and command watchdogs.
