# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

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
