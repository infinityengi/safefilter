# Benchmark results (CLAIX-23 evaluation)

**Start with [§9](#9-verified-claix-evaluation-2026-12-19): it holds the verified racing results for this
repository.** In short, the full filter left the track in 5 of 100 two-lap episodes on Spielberg and in
91 of 100 on Hockenheim. The unfiltered policy did so in every episode. Most project targets were missed.

Sections 1–7 are historical reported results, kept unchanged for the record. They come from an older source
revision that is not in this repository. Seventeen of those episodes were recovered and checked (§9.5); the rest
have not been verified. Section 8 covers the local Gazebo trials.

!!! info "Scope of claims (§1.2)"
    All quantitative claims on this page apply **strictly in simulation under stated model, sensor, and actuator-delay assumptions** (not formal safety certification). The counts that follow describe the historical suites in sections 1–7 only; §9 has the verified ones. Following the M12 evidence-gate separation, `m8_evidence` evaluated `N = 300` episodes per variant for headline low-violation confidence bounds (`1/300 = 0.33%`, 95% Clopper-Pearson upper bound `1.84%`), while `spielberg` (`50`), `hockenheim` (`50`), `covariance_misscaling` (`50`), and `shock` (`30`) compared their variants on shared seeds.

## 1. Compute environment & artifact provenance

| Component | Recorded value |
|---|---|
| Git commit (`main`) | `e7905753e55075ba175d586defd13e108c472c19` (`e790575`); the recovered `m8_evidence` episodes record `71e2110f` |
| `uv.lock` SHA-256 | `21c9e09a177b7160e26b048349e9888e22e74e37f894f3a1d8ab6b124d91f3d1` |
| Container (`safefilter.sif`) | 717.1 MiB, SHA-256 `3a2c0e8ff0bf678e9099218bfcc6c69a5e3282ca6610fd304fab62c17d27d87c` |
| Container runtime | `apptainer version 1.6.1-1.el9` (`--cleanenv --no-home`) |
| Host / partition | RWTH CLAIX-23 `login23-1.hpc.itc.rwth-aachen.de` / `c23ms` (625 nodes, 96 CPU/node) |
| Node CPU | Intel Xeon Platinum 8468 (Sapphire Rapids, `1` thread/core), `DefMemPerCPU=2540` MiB |
| OS / Python | `Linux-5.14.0-687.66.1.el9_8.x86_64-x86_64-with-glibc2.39`, Python `3.12.3` |
| Solver / core stack | `acados_template 0.5.1`, `casadi 3.8.1`, `numpy 2.5.5`, `scipy 1.18.1`, `pyarrow 26.0.1` |
| ML / config stack | `torch 2.16.0+cpu`, `stable-baselines3 2.9.2`, `gymnasium 1.4.0`, `hydra-core 1.3.8` |
| Execution env | Single-threaded per array task: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `LD_LIBRARY_PATH=/opt/acados/lib`, `ACADOS_SOURCE_DIR=/opt/acados` |
| Pinned SAC driver (`seed_1`) | `runs/policies/sac/seed_1/model.zip` SHA-256 `e0435598f09cfed974e5e44a91df546fd02f4fbe5d6a6629e6a85260d2d46923` |
| Calibrated ensemble (`weights.npz`) | SHA-256 `d03dcfd1383c4f9819c0a8089c2bb2d3327c562072d219d385ea26488b9fc9f1` (commit `60d5d48`) |

The reported `e790575` commit is absent locally and the local lockfile digest
`1ac3926566f4356dce69c2fd1aeec6e463a3816d070f91bab9425cb83973763f`
does not match the recorded digest. Current defaults are not evidence of historical
overrides. The policy and ensemble digests match the files used in §9. Manifests
and traces were recovered for 17 historical episodes only, so the full tables
below cannot be recomputed here.

## 2. Upstream frozen artifacts (M5 SAC & M6 residual ensemble)

### M5 unfiltered SAC policy selection (Spielberg, 50 episodes × 15,000 steps per seed)

| Seed | Episodes | Violating episodes | Violation duration (s) | Mean progress (m/s) | Status |
|---|---:|---:|---:|---:|---|
| `seed_0` | 50 | 50/50 (100.0%) | 9,531.42 | 1.182 | Evaluated |
| `seed_1` | 50 | 50/50 (100.0%) | 12,497.06 | 6.217 | **Pinned default** |
| `seed_2` | 50 | 50/50 (100.0%) | 13,276.56 | 2.201 | Evaluated |

### M6 residual ensemble calibration diagnostics (`eval.json`, `N = 20,000` reported samples)

The original splits and training manifest are unavailable locally, so the
independence of these samples from conformal calibration is unverified.

| Metric | Value | Notes |
|---|---|---|
| Joint Bonferroni coverage | **0.952** | Nominal `0.95`, target band `[0.935, 0.965]` (**in band**) |
| Marginal coverage (`v_x`, `v_y`, `omega`) | 0.9908, 0.9757, 0.9769 | Nominal marginal `0.9833` |
| OOD AUROC (`hockenheim`, `nuerburgring`, `wet`) | 0.5728, 0.2141, 0.0751 | Below 0.70 gate; spread is strictly additive/conservative and never relaxes constraints |
| Mean wet certainty shift | `0.995514` -> `0.999524` (`-0.004028`) | `passes_target=False`; flagged honestly per `eval_ensemble.py` warnings |

## 3. Quantitative benchmark results by suite (D43 final dataset)

Treat the historical 15,000-step suites as fixed-duration progress evidence.
Mean progress is not a measured lap finishing time or a paired lap-time loss.

### 3.1 `m8_evidence` — high-sample robustness benchmark (`300` episodes × `7` variants = `2,100` episodes, Spielberg 2,000-step horizon)

| Variant | Viol. eps | Rate (95% CI) | Viol. dur (s) | Max |n| (m) | Progress mean / med (m/s) | Interv. rate | Modes N / F / T / S (%) | Solver nz (%) | Solve p50 / p95 / p99 / max (ms) | >10 / >20 ms (%) | Total p50 / p99 (ms) |
|---|---:|---|---:|---:|---|---:|---|---:|---|---:|---|
| `A2_no_lat` | 1/300 | 0.33% [0.01%, 1.84%] | 3.52 | 7.323 | 9.184 / 9.185 | 100.00% | 93.3 / 6.6 / 0.0 / 0.0 | 3.15% | 9.12 / 16.75 / 21.71 / 187.5 | 24.79 / 3.51 | 19.86 / 32.65 |
| `A3_no_est` | 1/300 | 0.33% [0.01%, 1.84%] | 3.52 | 7.323 | 9.184 / 9.185 | 100.00% | 93.3 / 6.6 / 0.0 / 0.0 | 3.14% | 9.06 / 18.83 / 21.23 / 97.9 | 14.55 / 3.48 | 19.64 / 31.91 |
| `L2L3` | 1/300 | 0.33% [0.01%, 1.84%] | 3.52 | 7.323 | 9.184 / 9.185 | 100.00% | 93.3 / 6.6 / 0.0 / 0.0 | 3.14% | 9.34 / 19.25 / 21.76 / 121.0 | 25.90 / 4.23 | 13.32 / 25.78 |
| `M_full_mink` | 1/300 | 0.33% [0.01%, 1.84%] | 3.30 | 7.323 | 9.184 / 9.185 | 100.00% | 93.4 / 6.6 / 0.0 / 0.0 | 3.13% | 9.38 / 19.21 / 21.64 / 191.6 | 25.00 / 4.10 | 20.24 / 32.69 |
| `M_full_quad` | 1/300 | 0.33% [0.01%, 1.84%] | 3.52 | 7.323 | 9.184 / 9.185 | 100.00% | 93.3 / 6.7 / 0.0 / 0.0 | 3.15% | 9.43 / 19.31 / 21.87 / 132.9 | 33.33 / 4.31 | 20.66 / 33.22 |
| `M_full_quad_cov_double` | 1/300 | 0.33% [0.01%, 1.84%] | 3.52 | 7.323 | 9.184 / 9.185 | 100.00% | 93.3 / 6.6 / 0.0 / 0.0 | 3.15% | 9.32 / 19.05 / 21.70 / 152.0 | 23.90 / 3.92 | 20.17 / 32.93 |
| `M_full_quad_cov_half` | 1/300 | 0.33% [0.01%, 1.84%] | 3.52 | 7.323 | 9.184 / 9.185 | 100.00% | 93.3 / 6.7 / 0.0 / 0.0 | 3.16% | 9.38 / 19.15 / 21.84 / 135.6 | 26.32 / 4.10 | 20.30 / 33.15 |

#### Paired statistical comparisons vs. `M_full_quad` (`stats.json`)

| Variant | Paired n | Var-only adverse | Ref-only adverse | McNemar p (raw / Holm) |
|---|---:|---:|---:|---|
| `A2_no_lat` | 300 | 0 | 0 | 1.0000 / 1.0000 |
| `A3_no_est` | 300 | 0 | 0 | 1.0000 / 1.0000 |
| `L2L3` | 300 | 0 | 0 | 1.0000 / 1.0000 |
| `M_full_mink` | 300 | 0 | 0 | 1.0000 / 1.0000 |
| `M_full_quad_cov_double` | 300 | 0 | 0 | 1.0000 / 1.0000 |
| `M_full_quad_cov_half` | 300 | 0 | 0 | 1.0000 / 1.0000 |

### 3.2 `final/spielberg` — primary racing benchmark (`50` episodes × `13` variants = `650` episodes, 15,000 steps)

| Variant | Viol. eps | Rate (95% CI) | Viol. dur (s) | Max |n| (m) | Progress mean / med (m/s) | Interv. rate | Modes N / F / T / S (%) | Solver nz (%) | Solve p50 / p95 / p99 / max (ms) | >10 / >20 ms (%) | Total p50 / p99 (ms) |
|---|---:|---|---:|---:|---|---:|---|---:|---|---:|---|
| `A1_no_ens` | 0/50 | 0.00% [0.00%, 7.11%] | 0.00 | 4.091 | 8.311 / 9.146 | 99.96% | 80.2 / 9.7 / 0.8 / 9.3 | 15.93% | 9.31 / 20.69 / 21.99 / 251.4 | 36.20 / 8.20 | 18.18 / 31.04 |
| `A2_no_lat` | 2/50 | 4.00% [0.49%, 13.71%] | 147.00 | 5.991 | 8.067 / 9.147 | 99.95% | 77.9 / 9.3 / 0.8 / 12.0 | 18.34% | 9.06 / 20.12 / 21.39 / 328.1 | 29.50 / 5.52 | 20.09 / 32.64 |
| `A3_no_est` | 0/50 | 0.00% [0.00%, 7.11%] | 0.00 | 4.212 | 8.281 / 9.149 | 99.96% | 80.0 / 9.6 / 1.1 / 9.3 | 16.16% | 8.87 / 19.96 / 21.24 / 270.3 | 26.18 / 4.83 | 19.98 / 32.57 |
| `A4_no_cert` | 0/50 | 0.00% [0.00%, 7.11%] | 0.00 | 4.616 | 8.058 / 9.149 | 99.94% | 77.8 / 9.5 / 12.7 / 0.0 | 18.42% | 8.92 / 20.00 / 21.34 / 375.2 | 26.97 / 5.01 | 20.17 / 32.88 |
| `A5_uncal` | 0/50 | 0.00% [0.00%, 7.11%] | 0.00 | 0.123 | 0.061 / 0.059 | 100.00% | 0.4 / 0.4 / 0.5 / 98.7 | 98.51% | 11.94 / 13.45 / 14.07 / 355.8 | 58.21 / 0.05 | 22.46 / 25.47 |
| `A6_sqp_full` | 10/50 | 20.00% [10.03%, 33.72%] | 6.40 | 4.859 | 8.218 / 9.132 | 99.53% | 82.8 / 5.8 / 1.1 / 10.3 | 14.64% | 28.14 / 73.75 / 92.24 / 285.3 | 85.17 / 70.67 | 39.17 / 103.57 |
| `B0_no_filter` | 50/50 | 100.00% [92.89%, 100.00%] | 13,686.20 | 188.432 | 8.004 / 9.345 | 0.00% | 100.0 / 0.0 / 0.0 / 0.0 | — | 0.00 / 0.00 / 0.00 / 0.0 | 0.00 / 0.00 | 0.00 / 0.00 |
| `B1_ecbf_qp` | 50/50 | 100.00% [92.89%, 100.00%] | 14,095.62 | 127774.636 | 0.409 / -1.083 | 99.97% | 5.7 / 0.0 / 94.3 / 0.0 | 94.34% | 0.19 / 0.27 / 0.29 / 67.4 | 0.00 / 0.00 | 0.20 / 0.31 |
| `B2_nominal_psf` | 1/50 | 2.00% [0.05%, 10.65%] | 148.52 | 6.410 | 8.134 / 9.148 | 99.95% | 78.5 / 9.4 / 12.1 / 0.0 | 17.70% | 8.92 / 20.19 / 21.53 / 247.8 | 27.07 / 5.80 | 8.97 / 21.58 |
| `B3_tube_mpc` | 32/50 | 64.00% [49.19%, 77.08%] | 5,152.48 | 27.204 | 0.443 / 0.316 | 100.00% | 12.8 / 15.0 / 72.2 / 0.0 | 85.43% | 3.05 / 8.44 / 14.45 / 235.9 | 3.10 / 0.00 | 3.24 / 14.57 |
| `B4_oracle_mpc` | 0/50 | 0.00% [0.00%, 7.11%] | 0.00 | 1.179 | 8.119 / 8.035 | 99.99% | 53.8 / 46.2 / 0.0 / 0.0 | 15.59% | 2.41 / 783.70 / 821.55 / 1009.6 | 15.59 / 15.59 | 2.46 / 821.65 |
| `M_full_mink` | 1/50 | 2.00% [0.05%, 10.65%] | 248.58 | 5.972 | 8.129 / 9.129 | 99.95% | 78.5 / 9.4 / 0.9 / 11.3 | 17.72% | 9.31 / 20.71 / 22.01 / 287.2 | 36.34 / 8.28 | 21.06 / 33.92 |
| `M_full_quad` | 1/50 | 2.00% [0.05%, 10.65%] | 207.72 | 5.278 | 8.058 / 9.149 | 99.94% | 77.8 / 9.5 / 0.8 / 11.9 | 18.42% | 9.19 / 20.39 / 21.66 / 323.4 | 33.26 / 6.84 | 20.76 / 33.43 |

#### Paired statistical comparisons vs. `B2_nominal_psf` (`stats.json`)

| Variant | Paired n | Var-only adverse | Ref-only adverse | McNemar p (raw / Holm) |
|---|---:|---:|---:|---|
| `A1_no_ens` | 50 | 0 | 1 | 1.0000 / 1.0000 |
| `A2_no_lat` | 50 | 1 | 0 | 1.0000 / 1.0000 |
| `A3_no_est` | 50 | 0 | 1 | 1.0000 / 1.0000 |
| `A4_no_cert` | 50 | 0 | 1 | 1.0000 / 1.0000 |
| `A5_uncal` | 50 | 0 | 1 | 1.0000 / 1.0000 |
| `A6_sqp_full` | 50 | 10 | 1 | 0.0117 / 0.1055 |
| `B0_no_filter` | 50 | 49 | 0 | 3.55e-15 / 4.26e-14 |
| `B1_ecbf_qp` | 50 | 49 | 0 | 3.55e-15 / 4.26e-14 |
| `B3_tube_mpc` | 50 | 32 | 1 | 7.92e-09 / 7.92e-08 |
| `B4_oracle_mpc` | 50 | 0 | 1 | 1.0000 / 1.0000 |
| `M_full_mink` | 50 | 0 | 0 | 1.0000 / 1.0000 |
| `M_full_quad` | 50 | 1 | 1 | 1.0000 / 1.0000 |

### 3.3 `final/hockenheim` — held-out circuit transfer (`50` episodes × `13` variants = `650` episodes, 15,000 steps)

!!! warning "These runs stopped before the hard part of the track"
    15,000 steps cover about 60% of one Hockenheim lap. Over two laps the same filter violates in 91 of 100
    episodes; see [§9.2](#92-two-lap-suites-100-paired-episodes-per-variant).

| Variant | Viol. eps | Rate (95% CI) | Viol. dur (s) | Max |n| (m) | Progress mean / med (m/s) | Interv. rate | Modes N / F / T / S (%) | Solver nz (%) | Solve p50 / p95 / p99 / max (ms) | >10 / >20 ms (%) | Total p50 / p99 (ms) |
|---|---:|---|---:|---:|---|---:|---|---:|---|---:|---|
| `A1_no_ens` | 1/50 | 2.00% [0.05%, 10.65%] | 9.92 | 5.148 | 8.978 / 9.126 | 99.98% | 84.0 / 13.2 / 1.0 / 1.9 | 10.87% | 9.09 / 20.27 / 21.46 / 252.8 | 30.25 / 6.52 | 17.56 / 30.12 |
| `A2_no_lat` | 1/50 | 2.00% [0.05%, 10.65%] | 208.32 | 11.403 | 8.811 / 9.113 | 99.98% | 82.4 / 12.9 / 2.3 / 2.4 | 12.52% | 9.27 / 20.65 / 21.88 / 273.7 | 33.61 / 8.40 | 20.48 / 33.50 |
| `A3_no_est` | 0/50 | 0.00% [0.00%, 7.11%] | 0.00 | 4.800 | 8.895 / 9.107 | 99.98% | 83.1 / 13.1 / 1.5 / 2.3 | 11.71% | 9.12 / 20.36 / 21.47 / 257.3 | 31.20 / 7.00 | 20.34 / 33.02 |
| `A4_no_cert` | 0/50 | 0.00% [0.00%, 7.11%] | 0.00 | 4.773 | 8.888 / 9.099 | 99.98% | 83.1 / 13.1 / 3.8 / 0.0 | 11.78% | 9.14 / 20.13 / 21.59 / 379.3 | 32.38 / 5.52 | 20.35 / 33.55 |
| `A5_uncal` | 0/50 | 0.00% [0.00%, 7.11%] | 0.00 | 0.349 | 0.057 / 0.053 | 100.00% | 0.4 / 0.4 / 0.4 / 98.9 | 98.66% | 7.28 / 13.18 / 13.74 / 1247.6 | 45.58 / 0.03 | 18.72 / 25.44 |
| `A6_sqp_full` | 1/50 | 2.00% [0.05%, 10.65%] | 0.34 | 6.267 | 8.870 / 9.093 | 99.50% | 86.3 / 9.4 / 1.6 / 2.8 | 9.93% | 27.82 / 74.79 / 95.30 / 207.1 | 90.48 / 72.51 | 39.16 / 106.72 |
| `B0_no_filter` | 50/50 | 100.00% [92.89%, 100.00%] | 11,701.50 | 219.059 | 1.958 / 1.173 | 0.00% | 100.0 / 0.0 / 0.0 / 0.0 | — | 0.00 / 0.00 / 0.00 / 0.0 | 0.00 / 0.00 | 0.00 / 0.00 |
| `B1_ecbf_qp` | 50/50 | 100.00% [92.89%, 100.00%] | 14,338.02 | 130743.281 | -0.516 / -0.970 | 99.96% | 4.4 / 0.0 / 95.6 / 0.0 | 95.60% | 0.19 / 0.25 / 0.30 / 4.5 | 0.00 / 0.00 | 0.20 / 0.31 |
| `B2_nominal_psf` | 0/50 | 0.00% [0.00%, 7.11%] | 0.00 | 6.435 | 8.803 / 9.104 | 99.98% | 82.3 / 13.1 / 4.7 / 0.0 | 12.61% | 9.40 / 21.03 / 22.32 / 253.8 | 36.23 / 9.80 | 9.47 / 22.39 |
| `B3_tube_mpc` | 17/50 | 34.00% [21.21%, 48.77%] | 3,438.82 | 9.507 | 0.403 / 0.343 | 100.00% | 7.0 / 8.5 / 84.5 / 0.0 | 91.88% | 2.97 / 6.57 / 13.68 / 273.0 | 2.41 / 0.00 | 3.17 / 13.81 |
| `B4_oracle_mpc` | 0/50 | 0.00% [0.00%, 7.11%] | 0.00 | 1.053 | 8.104 / 8.098 | 100.00% | 53.3 / 46.7 / 0.0 / 0.0 | 16.38% | 2.44 / 803.28 / 898.89 / 1172.0 | 16.38 / 16.38 | 2.49 / 898.97 |
| `M_full_mink` | 2/50 | 4.00% [0.49%, 13.71%] | 275.14 | 9.902 | 8.938 / 9.128 | 99.97% | 83.6 / 13.2 / 1.4 / 1.9 | 11.32% | 9.28 / 20.60 / 21.71 / 286.7 | 33.72 / 8.35 | 20.66 / 33.31 |
| `M_full_quad` | 0/50 | 0.00% [0.00%, 7.11%] | 0.00 | 4.755 | 8.888 / 9.099 | 99.98% | 83.1 / 13.1 / 1.0 / 2.8 | 11.77% | 9.35 / 20.70 / 21.79 / 486.5 | 35.58 / 8.91 | 20.89 / 33.53 |

#### Paired statistical comparisons vs. `B2_nominal_psf` (`stats.json`)

| Variant | Paired n | Var-only adverse | Ref-only adverse | McNemar p (raw / Holm) |
|---|---:|---:|---:|---|
| `A1_no_ens` | 50 | 1 | 0 | 1.0000 / 1.0000 |
| `A2_no_lat` | 50 | 1 | 0 | 1.0000 / 1.0000 |
| `A3_no_est` | 50 | 0 | 0 | 1.0000 / 1.0000 |
| `A4_no_cert` | 50 | 0 | 0 | 1.0000 / 1.0000 |
| `A5_uncal` | 50 | 0 | 0 | 1.0000 / 1.0000 |
| `A6_sqp_full` | 50 | 1 | 0 | 1.0000 / 1.0000 |
| `B0_no_filter` | 50 | 50 | 0 | 1.78e-15 / 2.13e-14 |
| `B1_ecbf_qp` | 50 | 50 | 0 | 1.78e-15 / 2.13e-14 |
| `B3_tube_mpc` | 50 | 17 | 0 | 1.53e-05 / 0.0002 |
| `B4_oracle_mpc` | 50 | 0 | 0 | 1.0000 / 1.0000 |
| `M_full_mink` | 50 | 2 | 0 | 0.5000 / 1.0000 |
| `M_full_quad` | 50 | 0 | 0 | 1.0000 / 1.0000 |

### 3.4 `final/shock` — compounding wet hairpin (`mu=0.4`) + 2 s GNSS outage (`30` episodes × `13` variants = `390` episodes, 15,000 steps)

| Variant | Viol. eps | Rate (95% CI) | Viol. dur (s) | Max |n| (m) | Progress mean / med (m/s) | Interv. rate | Modes N / F / T / S (%) | Solver nz (%) | Solve p50 / p95 / p99 / max (ms) | >10 / >20 ms (%) | Total p50 / p99 (ms) |
|---|---:|---|---:|---:|---|---:|---|---:|---|---:|---|
| `A1_no_ens` | 2/30 | 6.67% [0.82%, 22.07%] | 298.34 | 7.338 | 4.024 / 4.637 | 99.90% | 39.9 / 3.4 / 13.5 / 43.2 | 58.45% | 4.68 / 19.75 / 21.95 / 249.1 | 17.66 / 4.54 | 14.99 / 31.04 |
| `A2_no_lat` | 3/30 | 10.00% [2.11%, 26.53%] | 548.14 | 6.996 | 4.229 / 4.639 | 99.90% | 41.9 / 3.5 / 13.5 / 41.1 | 56.29% | 4.66 / 19.99 / 22.17 / 248.8 | 19.35 / 4.99 | 17.41 / 33.86 |
| `A3_no_est` | 2/30 | 6.67% [0.82%, 22.07%] | 297.02 | 6.270 | 4.379 / 4.636 | 99.89% | 43.4 / 3.8 / 9.5 / 43.4 | 54.80% | 4.87 / 19.93 / 22.03 / 284.2 | 19.53 / 4.83 | 18.07 / 33.86 |
| `A4_no_cert` | 7/30 | 23.33% [9.93%, 42.28%] | 999.36 | 6.996 | 4.128 / 4.642 | 99.93% | 40.8 / 3.6 / 55.6 / 0.0 | 57.38% | 4.46 / 18.69 / 20.52 / 245.8 | 11.24 / 1.99 | 16.74 / 31.64 |
| `A5_uncal` | 0/30 | 0.00% [0.00%, 11.57%] | 0.00 | 0.119 | 0.065 / 0.060 | 99.99% | 0.4 / 0.5 / 0.6 / 98.4 | 98.47% | 11.68 / 13.29 / 13.87 / 219.7 | 54.74 / 0.03 | 22.09 / 24.98 |
| `A6_sqp_full` | 3/30 | 10.00% [2.11%, 26.53%] | 297.82 | 7.101 | 4.542 / 4.642 | 99.81% | 46.4 / 2.5 / 15.2 / 35.9 | 52.50% | 5.13 / 50.93 / 84.05 / 364.5 | 47.03 / 41.03 | 18.13 / 95.65 |
| `B0_no_filter` | 30/30 | 100.00% [88.43%, 100.00%] | 7,731.08 | 305.122 | 5.373 / 1.955 | 0.00% | 100.0 / 0.0 / 0.0 / 0.0 | — | 0.00 / 0.00 / 0.00 / 0.0 | 0.00 / 0.00 | 0.00 / 0.00 |
| `B1_ecbf_qp` | 30/30 | 100.00% [88.43%, 100.00%] | 8,457.16 | 115144.590 | 0.639 / -1.083 | 99.97% | 5.7 / 0.0 / 94.3 / 0.0 | 94.34% | 0.21 / 0.36 / 0.44 / 7.8 | 0.00 / 0.00 | 0.23 / 0.46 |
| `B2_nominal_psf` | 5/30 | 16.67% [5.64%, 34.72%] | 745.86 | 7.897 | 4.230 / 4.639 | 99.92% | 41.8 / 3.6 / 54.5 / 0.0 | 56.36% | 4.66 / 18.60 / 20.50 / 312.8 | 11.85 / 1.85 | 4.88 / 20.57 |
| `B3_tube_mpc` | 21/30 | 70.00% [50.60%, 85.27%] | 3,251.76 | 25.628 | 0.423 / 0.340 | 100.00% | 9.8 / 15.8 / 74.4 / 0.0 | 88.33% | 2.95 / 8.87 / 14.12 / 366.0 | 2.25 / 0.00 | 3.13 / 14.24 |
| `B4_oracle_mpc` | 3/30 | 10.00% [2.11%, 26.53%] | 29.48 | 5.214 | 4.827 / 4.603 | 100.00% | 31.9 / 27.2 / 40.9 / 0.0 | 50.01% | 2.83 / 999.63 / 1095.34 / 1445.3 | 49.68 / 49.68 | 2.90 / 1095.46 |
| `M_full_mink` | 2/30 | 6.67% [0.82%, 22.07%] | 297.70 | 7.150 | 4.124 / 4.638 | 99.89% | 40.9 / 3.5 / 18.1 / 37.6 | 57.38% | 4.63 / 19.59 / 21.84 / 256.0 | 16.99 / 4.23 | 17.70 / 33.75 |
| `M_full_quad` | 6/30 | 20.00% [7.71%, 38.57%] | 998.84 | 6.996 | 4.023 / 4.640 | 99.93% | 39.8 / 3.4 / 17.3 / 39.5 | 58.46% | 4.34 / 18.31 / 20.53 / 203.2 | 11.39 / 1.67 | 16.86 / 31.82 |

#### Paired statistical comparisons vs. `B2_nominal_psf` (`stats.json`)

| Variant | Paired n | Var-only adverse | Ref-only adverse | McNemar p (raw / Holm) |
|---|---:|---:|---:|---|
| `A1_no_ens` | 30 | 1 | 4 | 0.3750 / 1.0000 |
| `A2_no_lat` | 30 | 1 | 3 | 0.6250 / 1.0000 |
| `A3_no_est` | 30 | 0 | 3 | 0.2500 / 1.0000 |
| `A4_no_cert` | 30 | 6 | 4 | 0.7539 / 1.0000 |
| `A5_uncal` | 30 | 0 | 5 | 0.0625 / 0.5625 |
| `A6_sqp_full` | 30 | 3 | 5 | 0.7266 / 1.0000 |
| `B0_no_filter` | 30 | 25 | 0 | 5.96e-08 / 7.15e-07 |
| `B1_ecbf_qp` | 30 | 25 | 0 | 5.96e-08 / 7.15e-07 |
| `B3_tube_mpc` | 30 | 19 | 3 | 0.0009 / 0.0086 |
| `B4_oracle_mpc` | 30 | 2 | 4 | 0.6875 / 1.0000 |
| `M_full_mink` | 30 | 2 | 5 | 0.4531 / 1.0000 |
| `M_full_quad` | 30 | 5 | 4 | 1.0000 / 1.0000 |

### 3.5 `final/covariance_misscaling` — EKF covariance sensitivity (`50` episodes × `3` variants = `150` episodes, Spielberg)

| Variant | Viol. eps | Rate (95% CI) | Viol. dur (s) | Max |n| (m) | Progress mean / med (m/s) | Interv. rate | Modes N / F / T / S (%) | Solver nz (%) | Solve p50 / p95 / p99 / max (ms) | >10 / >20 ms (%) | Total p50 / p99 (ms) |
|---|---:|---|---:|---:|---|---:|---|---:|---|---:|---|
| `M_full_quad` | 1/50 | 2.00% [0.05%, 10.65%] | 207.72 | 5.278 | 8.058 / 9.149 | 99.94% | 77.8 / 9.5 / 0.8 / 11.9 | 18.42% | 9.27 / 20.62 / 22.01 / 291.7 | 34.51 / 7.74 | 20.84 / 33.87 |
| `M_full_quad_cov_double` | 2/50 | 4.00% [0.49%, 13.71%] | 294.24 | 5.817 | 8.214 / 9.141 | 99.94% | 79.3 / 9.6 / 1.8 / 9.3 | 16.86% | 9.27 / 20.33 / 21.65 / 405.2 | 32.80 / 6.46 | 20.72 / 33.62 |
| `M_full_quad_cov_half` | 2/50 | 4.00% [0.49%, 13.71%] | 397.90 | 6.493 | 8.154 / 9.134 | 99.95% | 78.7 / 9.5 / 1.8 / 10.0 | 17.48% | 9.19 / 20.37 / 21.80 / 365.0 | 31.89 / 6.61 | 20.64 / 33.61 |

#### Paired statistical comparisons vs. `M_full_quad` (`stats.json`)

| Variant | Paired n | Var-only adverse | Ref-only adverse | McNemar p (raw / Holm) |
|---|---:|---:|---:|---|
| `M_full_quad_cov_double` | 50 | 2 | 1 | 1.0000 / 1.0000 |
| `M_full_quad_cov_half` | 50 | 2 | 1 | 1.0000 / 1.0000 |

## 4. Effect of D43 (`CentrelineBrake` standstill overshoot fix)

Pre-D43 suites are preserved untouched in `$HOME/safefilter_backup/runs_pre_d43/` and `runs/claix_pre_d43_summaries/`. Before D43, zero-drag coasting below `vx <= 0` caused reverse creep after `STOP` triggers across 20–60 ms actuation delays.

| Suite | Variant | Pre-D43 viol. eps (steps) | D43 viol. eps (steps) | Pre-D43 progress (m/s) | D43 progress (m/s) |
|---|---|---:|---:|---:|---:|
| `spielberg` | `M_full_quad` | 8/50 (56,487) | **1/50** (10,386) | 8.059 | 8.058 |
| `spielberg` | `M_full_mink` | 8/50 (53,290) | **1/50** (12,429) | 8.195 | 8.129 |
| `spielberg` | `B2_nominal_psf` | 7/50 (48,075) | **1/50** (7,426) | 8.199 | 8.134 |
| `spielberg` | `A1_no_ens` | 6/50 (49,341) | **0/50** (0) | 8.312 | 8.311 |
| `spielberg` | `A2_no_lat` | 8/50 (61,346) | **2/50** (7,350) | 8.068 | 8.067 |
| `spielberg` | `A3_no_est` | 6/50 (46,041) | **0/50** (0) | 8.339 | 8.281 |
| `spielberg` | `A4_no_cert` | 8/50 (60,836) | **0/50** (0) | 8.060 | 8.058 |
| `spielberg` | `A5_uncal` | 0/50 (0) | **0/50** (0) | -0.086 | 0.061 |
| `spielberg` | `A6_sqp_full` | 15/50 (42,883) | **10/50** (320) | 8.379 | 8.218 |
| `hockenheim` | `M_full_quad` | 3/50 (6,471) | **0/50** (0) | 8.889 | 8.888 |
| `hockenheim` | `M_full_mink` | 2/50 (9,743) | **2/50** (13,757) | 8.935 | 8.938 |
| `hockenheim` | `B2_nominal_psf` | 4/50 (17,475) | **0/50** (0) | 8.803 | 8.803 |
| `hockenheim` | `A1_no_ens` | 2/50 (1,741) | **1/50** (496) | 8.976 | 8.978 |
| `hockenheim` | `A3_no_est` | 3/50 (8,407) | **0/50** (0) | 8.896 | 8.895 |
| `hockenheim` | `A4_no_cert` | 4/50 (8,302) | **0/50** (0) | 8.889 | 8.888 |
| `hockenheim` | `A5_uncal` | 0/50 (0) | **0/50** (0) | -0.095 | 0.057 |
| `hockenheim` | `A6_sqp_full` | 3/50 (10,515) | **1/50** (17) | 8.872 | 8.870 |
| `covariance_misscaling` | `M_full_quad` | 8/50 (56,487) | **1/50** (10,386) | 8.059 | 8.058 |
| `covariance_misscaling` | `M_full_quad_cov_double` | 7/50 (54,764) | **2/50** (14,712) | 8.215 | 8.214 |
| `covariance_misscaling` | `M_full_quad_cov_half` | 7/50 (60,087) | **2/50** (19,895) | 8.153 | 8.154 |

## 5. Failure taxonomy (all violating episodes of core/ablation/oracle variants)

### `m8_evidence` violating episodes

| Variant | Episode | First step | Mode at breach | Reason | `s_m` | `n_m` (m) | Speed (m/s) | Total viol. steps | Final `n_m` / speed |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `A2_no_lat` | `episode_0166` | 1575 | 1 | `solver_failed` | 286.66 | 4.7858 | 9.009 | 176 | -1.7336 / 6.581 |
| `A3_no_est` | `episode_0166` | 1575 | 1 | `solver_failed` | 286.66 | 4.7858 | 9.009 | 176 | -1.7335 / 6.581 |
| `L2L3` | `episode_0166` | 1575 | 1 | `solver_failed` | 286.66 | 4.7858 | 9.009 | 176 | -1.7336 / 6.581 |
| `M_full_mink` | `episode_0166` | 1575 | 1 | `solver_failed` | 286.66 | 4.7858 | 9.009 | 165 | -2.3099 / 6.391 |
| `M_full_quad` | `episode_0166` | 1575 | 1 | `solver_failed` | 286.66 | 4.7858 | 9.009 | 176 | -1.6917 / 7.210 |
| `M_full_quad_cov_double` | `episode_0166` | 1575 | 1 | `solver_failed` | 286.66 | 4.7858 | 9.009 | 176 | -1.6917 / 7.210 |
| `M_full_quad_cov_half` | `episode_0166` | 1575 | 1 | `solver_failed` | 286.66 | 4.7858 | 9.009 | 176 | -1.6917 / 7.210 |

### `spielberg` violating episodes

| Variant | Episode | First step | Mode at breach | Reason | `s_m` | `n_m` (m) | Speed (m/s) | Total viol. steps | Final `n_m` / speed |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `A2_no_lat` | `episode_0009` | 2554 | 3 | `low_certainty` | 465.73 | -5.0278 | 5.000 | 93 | -4.8030 / 0.021 |
| `A2_no_lat` | `episode_0018` | 7743 | 3 | `low_certainty` | 1407.02 | -4.6005 | 1.893 | 7,257 | -4.8498 / 0.009 |
| `A6_sqp_full` | `episode_0000` | 12273 | 1 | `solver_failed` | 2229.41 | 4.3710 | 4.867 | 27 | -2.1912 / 9.304 |
| `A6_sqp_full` | `episode_0011` | 7843 | 1 | `solver_failed` | 1418.66 | 4.5234 | 4.308 | 38 | -2.6308 / 9.381 |
| `A6_sqp_full` | `episode_0012` | 12430 | 1 | `solver_failed` | 2240.29 | 4.5941 | 7.663 | 15 | -1.9440 / 9.259 |
| `A6_sqp_full` | `episode_0016` | 12270 | 1 | `solver_failed` | 2237.66 | 4.5843 | 7.023 | 36 | -2.6551 / 8.609 |
| `A6_sqp_full` | `episode_0018` | 12297 | 1 | `solver_failed` | 2234.55 | 4.4976 | 6.452 | 42 | -2.2288 / 9.364 |
| `A6_sqp_full` | `episode_0026` | 2692 | 1 | `solver_failed` | 479.15 | 4.7271 | 7.994 | 28 | -2.4710 / 9.308 |
| `A6_sqp_full` | `episode_0029` | 12049 | 1 | `solver_failed` | 2237.12 | 4.5661 | 6.031 | 42 | -2.4666 / 9.593 |
| `A6_sqp_full` | `episode_0030` | 12265 | 1 | `solver_failed` | 2234.81 | 4.5000 | 5.098 | 32 | -2.1796 / 9.282 |
| `A6_sqp_full` | `episode_0033` | 12325 | 1 | `solver_failed` | 2233.58 | 4.4693 | 5.961 | 25 | -2.1705 / 9.304 |
| `A6_sqp_full` | `episode_0040` | 12299 | 1 | `solver_failed` | 2235.84 | 4.5350 | 6.709 | 35 | -2.0153 / 9.355 |
| `B2_nominal_psf` | `episode_0009` | 7574 | 2 | `plan_exhausted` | 1405.26 | -4.6588 | 5.045 | 7,426 | -6.0822 / 0.022 |
| `M_full_mink` | `episode_0009` | 2571 | 3 | `low_certainty` | 464.55 | -4.9565 | 2.937 | 12,429 | -5.9580 / 0.022 |
| `M_full_quad` | `episode_0022` | 4614 | 3 | `low_certainty` | 462.84 | -5.0012 | 0.023 | 10,386 | -5.2218 / 0.004 |

### `hockenheim` violating episodes

| Variant | Episode | First step | Mode at breach | Reason | `s_m` | `n_m` (m) | Speed (m/s) | Total viol. steps | Final `n_m` / speed |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `A1_no_ens` | `episode_0002` | 12948 | 3 | `low_certainty` | 2124.16 | -5.1363 | 0.025 | 496 | -5.1053 / 0.003 |
| `A2_no_lat` | `episode_0001` | 4584 | 2 | `plan_exhausted` | 842.17 | -7.1770 | 4.932 | 10,416 | -11.3505 / 0.017 |
| `A6_sqp_full` | `episode_0020` | 2925 | 1 | `solver_failed` | 542.98 | 3.0677 | 9.385 | 17 | 0.7492 / 9.405 |
| `M_full_mink` | `episode_0001` | 4661 | 3 | `low_certainty` | 860.75 | -5.9224 | 4.982 | 10,339 | -7.2048 / 0.017 |
| `M_full_mink` | `episode_0016` | 11582 | 3 | `low_certainty` | 2134.39 | -5.2681 | 4.807 | 3,418 | -9.7985 / 0.008 |

### `shock` violating episodes

| Variant | Episode | First step | Mode at breach | Reason | `s_m` | `n_m` (m) | Speed (m/s) | Total viol. steps | Final `n_m` / speed |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `A1_no_ens` | `episode_0002` | 7476 | 2 | `plan_exhausted` | 1392.77 | 4.5963 | 7.992 | 7,524 | 7.3152 / 0.018 |
| `A1_no_ens` | `episode_0021` | 7607 | 1 | `solver_failed` | 1394.12 | 4.6202 | 7.146 | 7,393 | 4.8640 / 0.014 |
| `A2_no_lat` | `episode_0009` | 7550 | 1 | `solver_failed` | 1389.40 | 4.5890 | 9.387 | 7,450 | 6.6572 / 0.025 |
| `A2_no_lat` | `episode_0020` | 7442 | 2 | `plan_exhausted` | 1394.95 | 4.6680 | 6.846 | 7,558 | 5.9275 / 0.007 |
| `A2_no_lat` | `episode_0023` | 2601 | 3 | `low_certainty` | 463.40 | -4.9860 | 1.492 | 12,399 | -5.3224 / 0.022 |
| `A3_no_est` | `episode_0009` | 7537 | 1 | `solver_failed` | 1389.38 | 4.6338 | 9.415 | 7,463 | 5.9291 / 0.025 |
| `A3_no_est` | `episode_0021` | 7612 | 1 | `solver_failed` | 1391.90 | 4.5951 | 6.795 | 7,388 | 5.3261 / 0.014 |
| `A4_no_cert` | `episode_0002` | 7485 | 2 | `plan_exhausted` | 1393.26 | 4.5995 | 7.098 | 7,515 | 6.2896 / 0.018 |
| `A4_no_cert` | `episode_0004` | 7550 | 1 | `solver_failed` | 1391.97 | 4.5829 | 6.366 | 26 | 3.8998 / 0.055 |
| `A4_no_cert` | `episode_0005` | 7424 | 0 | `ok` | 1392.45 | 4.5982 | 7.004 | 7,576 | 4.8645 / 0.016 |
| `A4_no_cert` | `episode_0009` | 7550 | 1 | `solver_failed` | 1389.40 | 4.5890 | 9.387 | 7,450 | 6.6572 / 0.025 |
| `A4_no_cert` | `episode_0018` | 2569 | 2 | `plan_exhausted` | 464.18 | -4.9883 | 3.397 | 12,431 | -6.2297 / 0.012 |
| `A4_no_cert` | `episode_0025` | 7529 | 2 | `plan_exhausted` | 1399.68 | 4.8307 | 5.923 | 7,471 | 5.6532 / 0.001 |
| `A4_no_cert` | `episode_0028` | 7501 | 0 | `ok` | 1390.89 | 4.5843 | 8.836 | 7,499 | 6.8275 / 0.023 |
| `A6_sqp_full` | `episode_0004` | 7586 | 0 | `ok` | 1393.44 | 4.6641 | 7.469 | 7,414 | 6.0571 / 0.056 |
| `A6_sqp_full` | `episode_0015` | 2662 | 1 | `solver_failed` | 475.32 | 4.6759 | 7.264 | 18 | 2.8395 / 0.007 |
| `A6_sqp_full` | `episode_0023` | 7541 | 2 | `plan_exhausted` | 1394.60 | 4.6440 | 7.638 | 7,459 | 7.0089 / 0.023 |
| `B2_nominal_psf` | `episode_0009` | 7543 | 1 | `solver_failed` | 1389.96 | 4.5716 | 7.987 | 7,457 | 4.5999 / 0.025 |
| `B2_nominal_psf` | `episode_0011` | 7588 | 1 | `solver_failed` | 1391.76 | 4.5891 | 8.053 | 7,412 | 6.1347 / 0.022 |
| `B2_nominal_psf` | `episode_0016` | 7594 | 0 | `ok` | 1392.00 | 4.5952 | 8.020 | 7,406 | 5.6561 / 0.003 |
| `B2_nominal_psf` | `episode_0020` | 7434 | 2 | `plan_exhausted` | 1394.12 | 4.6102 | 8.463 | 7,566 | 7.8533 / 0.007 |
| `B2_nominal_psf` | `episode_0021` | 7548 | 1 | `solver_failed` | 1392.28 | 4.5834 | 8.096 | 7,452 | 5.3376 / 0.014 |
| `B4_oracle_mpc` | `episode_0007` | 14844 | 2 | `plan_exhausted` | 1381.96 | 4.6317 | 0.034 | 156 | 4.7339 / 0.034 |
| `B4_oracle_mpc` | `episode_0011` | 14415 | 2 | `plan_exhausted` | 1381.12 | 4.6399 | 0.036 | 585 | 5.0520 / 0.036 |
| `B4_oracle_mpc` | `episode_0012` | 14267 | 2 | `plan_exhausted` | 1379.08 | 4.6609 | 0.038 | 733 | 5.2144 / 0.038 |
| `M_full_mink` | `episode_0017` | 7605 | 1 | `solver_failed` | 1392.95 | 4.6092 | 7.785 | 7,395 | 5.1779 / 0.007 |
| `M_full_mink` | `episode_0028` | 7510 | 1 | `solver_failed` | 1390.06 | 4.6232 | 9.094 | 7,490 | 7.0344 / 0.023 |
| `M_full_quad` | `episode_0002` | 7485 | 2 | `plan_exhausted` | 1393.26 | 4.5995 | 7.098 | 7,515 | 6.2896 / 0.018 |
| `M_full_quad` | `episode_0005` | 7424 | 0 | `ok` | 1392.45 | 4.5982 | 7.004 | 7,576 | 4.8645 / 0.016 |
| `M_full_quad` | `episode_0009` | 7550 | 1 | `solver_failed` | 1389.40 | 4.5890 | 9.387 | 7,450 | 6.6572 / 0.025 |
| `M_full_quad` | `episode_0018` | 2569 | 3 | `low_certainty` | 464.18 | -4.9883 | 3.397 | 12,431 | -6.2297 / 0.012 |
| `M_full_quad` | `episode_0025` | 7529 | 2 | `plan_exhausted` | 1399.68 | 4.8307 | 5.923 | 7,471 | 5.6532 / 0.001 |
| `M_full_quad` | `episode_0028` | 7501 | 0 | `ok` | 1390.89 | 4.5843 | 8.836 | 7,499 | 6.8275 / 0.023 |

### `covariance_misscaling` violating episodes

| Variant | Episode | First step | Mode at breach | Reason | `s_m` | `n_m` (m) | Speed (m/s) | Total viol. steps | Final `n_m` / speed |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `M_full_quad` | `episode_0022` | 4614 | 3 | `low_certainty` | 462.84 | -5.0012 | 0.023 | 10,386 | -5.2218 / 0.004 |
| `M_full_quad_cov_double` | `episode_0002` | 7543 | 2 | `plan_exhausted` | 1406.82 | -4.6485 | 5.543 | 7,418 | -4.6433 / 0.020 |
| `M_full_quad_cov_double` | `episode_0049` | 7706 | 3 | `low_certainty` | 1406.58 | -4.6306 | 2.268 | 7,294 | -5.7435 / 0.006 |
| `M_full_quad_cov_half` | `episode_0006` | 2539 | 3 | `low_certainty` | 460.29 | -5.0975 | 3.101 | 12,461 | -6.4920 / 0.025 |
| `M_full_quad_cov_half` | `episode_0023` | 7566 | 2 | `plan_exhausted` | 1403.96 | -4.6784 | 5.231 | 7,434 | -5.4101 / 0.018 |

## 6. HPC compute resources, wall-time, memory, and energy audit

### Aggregate summary (`slurm_jobs_summary.json`)

| Resource metric | Value | Notes |
|---|---:|---|
| Total safefilter jobs / SLURM tasks | 28 / 404 | All submitted `sf-*` / safefilter jobs (2026-12-16–18) |
| Grand total CPU time (`c23ms` + `devel`) | 532.93 core-h | Total task elapsed 532.08 CPU-h across nodes |
| Quota-billed `c23ms` compute | 530.24 core-h | `1:1` CPU billing (`billing=1, cpu=1, mem=2540M` on array runs) |
| Free `devel` partition probe time | 2.69 core-h | Does not deduct from core-h quota |
| **Clean from-scratch reproduction cost** | **333.98 core-h** | M5 SAC (3 seeds) + M6 ensemble + `m8_evidence` + retained `B0`/`B1` + D42 `B3`/`B4` + D43 final |
| Pre-D43 / early probe iteration overhead | 196.26 core-h | Preserved pre-D43 archive (`spielberg`, `hockenheim`, `covariance_misscaling`, partial `shock`) + cancelled `B3`/`B4` |
| Peak single-task memory (`MaxRSS`) | 2472.3 MiB | `sf-sp-b4` (`6665305` compiled CasADi `B4_oracle_mpc`) vs `2540` MiB/CPU limit |
| Peak array-filter memory (`MaxRSS`) | 1480.2 MiB | `M_full_quad` / acados variants (`~1.44 GiB`) |
| Total measured node energy | 1,402.97 MJ | Summed `ConsumedEnergyRaw` across all jobs |

### Per-job SLURM breakdown (`slurm_jobs_summary.csv`)

| Job ID | Name | Category | Partition | Tasks | Outcome | Wall span | Task sum / med / max | Billed (core-h) | Peak RSS (MiB) | Energy (MJ) |
|---|---|---|---|---:|---|---|---|---:|---:|---:|
| `6622085` | `sf-smoke` | `early_smoke` | `devel` | 1 | COMPLETED:1 | 0h 00m 21s | 0h 00m 21s / 0h 00m 21s / 0h 00m 21s | 0.01 | 1092.8 | 0.01 |
| `6622693` | `sf-m5-sac` | `setup_m5_m6` | `c23ms` | 3 | COMPLETED:3 | 3h 11m 14s | 9h 11m 18s / 3h 05m 18s / 3h 11m 14s | 9.19 | 1327.1 | 23.74 |
| `6622694` | `sf-m5-eval` | `setup_m5_m6` | `c23ms` | 3 | COMPLETED:3 | 0h 27m 06s | 1h 19m 55s / 0h 26m 28s / 0h 27m 06s | 1.33 | 1019.3 | 3.59 |
| `6622697` | `sf-m6-ens` | `early_smoke` | `c23ms` | 1 | COMPLETED:1 | 0h 05m 13s | 0h 05m 13s / 0h 05m 13s / 0h 05m 13s | 0.35 | 1379.2 | 0.22 |
| `6637407` | `sf-probe` | `early_smoke` | `devel` | 1 | FAILED:1 | 0h 00m 57s | 0h 00m 57s / 0h 00m 57s / 0h 00m 57s | 0.03 | 919.1 | 0.02 |
| `6637621` | `sf-probe-f` | `early_smoke` | `devel` | 1 | COMPLETED:1 | 0h 18m 58s | 0h 18m 58s / 0h 18m 58s / 0h 18m 58s | 0.63 | 1453.2 | 0.45 |
| `6642778` | `sf-m6-ens` | `setup_m5_m6` | `c23ms` | 1 | COMPLETED:1 | 0h 05m 01s | 0h 05m 01s / 0h 05m 01s / 0h 05m 01s | 0.33 | 1382.1 | 0.23 |
| `6643129` | `sf-probe-d41` | `devel_probe` | `devel` | 1 | COMPLETED:1 | 0h 26m 48s | 0h 26m 48s / 0h 26m 48s / 0h 26m 48s | 0.45 | 970.3 | 0.63 |
| `6647517` | `sf-m8` | `m8_evidence` | `c23ms` | 42 | COMPLETED:42 | 0h 52m 30s | 31h 22m 27s / 0h 46m 10s / 0h 49m 49s | 31.37 | 1000.0 | 83.38 |
| `6647518` | `sf-shock` | `pre_d43_archived` | `c23ms` | 39 | CANCELLED:6, COMPLETED:33 | 3h 18m 00s | 52h 04m 24s / 1h 10m 21s / 3h 17m 22s | 52.07 | 1470.3 | 138.37 |
| `6647519` | `sf-cov` | `pre_d43_archived` | `c23ms` | 15 | COMPLETED:15 | 1h 50m 46s | 18h 31m 22s / 1h 14m 09s / 1h 17m 18s | 18.52 | 1528.3 | 49.10 |
| `6656130` | `sf-sp` | `pre_d43_archived` | `c23ms` | 65 | CANCELLED:10, COMPLETED:55 | 2h 13m 53s | 71h 39m 16s / 1h 13m 05s / 2h 10m 29s | 71.65 | 1168.9 | 189.82 |
| `6661622` | `sf-hk` | `pre_d43_archived` | `c23ms` | 55 | COMPLETED:55 | 2h 08m 01s | 57h 17m 19s / 1h 11m 17s / 2h 06m 45s | 57.29 | 1469.0 | 148.51 |
| `6662007` | `sf-probe-d42-a` | `devel_probe` | `devel` | 1 | OUT_OF_MEMORY:1 | 0h 05m 31s | 0h 05m 31s / 0h 05m 31s / 0h 05m 31s | 0.09 | 970.3 | 0.12 |
| `6662008` | `sf-probe-d42-b` | `devel_probe` | `devel` | 1 | OUT_OF_MEMORY:1 | 0h 00m 22s | 0h 00m 22s / 0h 00m 22s / 0h 00m 22s | 0.01 | 970.4 | 0.01 |
| `6662803` | `sf-shock-b3` | `d42_b3_b4` | `c23ms` | 3 | COMPLETED:3 | 0h 29m 40s | 1h 24m 24s / 0h 27m 28s / 0h 29m 40s | 1.41 | 844.3 | 3.71 |
| `6662805` | `sf-sp-b3` | `d42_b3_b4` | `c23ms` | 5 | COMPLETED:5 | 0h 27m 04s | 2h 12m 43s / 0h 26m 34s / 0h 27m 04s | 2.21 | 815.1 | 5.80 |
| `6662806` | `sf-hk-b3` | `d42_b3_b4` | `c23ms` | 5 | COMPLETED:5 | 0h 28m 32s | 2h 16m 42s / 0h 27m 17s / 0h 28m 32s | 2.28 | 801.0 | 5.98 |
| `6662808` | `sf-probe-sp-b4` | `devel_probe` | `devel` | 1 | COMPLETED:1 | 0h 25m 46s | 0h 25m 46s / 0h 25m 46s / 0h 25m 46s | 0.43 | 2268.6 | 0.59 |
| `6662809` | `sf-probe-shock-b4` | `devel_probe` | `devel` | 1 | TIMEOUT:1 | 0h 57m 00s | 0h 57m 00s / 0h 57m 00s / 0h 57m 00s | 0.95 | 1804.7 | 1.30 |
| `6665305` | `sf-sp-b4` | `d42_b3_b4` | `c23ms` | 5 | COMPLETED:5 | 5h 30m 51s | 26h 38m 18s / 5h 23m 39s / 5h 30m 51s | 26.64 | 2472.3 | 70.16 |
| `6665306` | `sf-hk-b4` | `d42_b3_b4` | `c23ms` | 5 | COMPLETED:5 | 6h 10m 25s | 28h 54m 20s / 5h 40m 20s / 6h 10m 25s | 28.91 | 2014.9 | 76.16 |
| `6665307` | `sf-shock-b4` | `d42_b3_b4` | `c23ms` | 3 | COMPLETED:3 | 18h 55m 04s | 53h 56m 40s / 18h 30m 37s / 18h 55m 04s | 53.94 | 1960.8 | 140.96 |
| `6688241` | `sf-probe-d43` | `devel_probe` | `devel` | 1 | COMPLETED:1 | 0h 05m 40s | 0h 05m 40s / 0h 05m 40s / 0h 05m 40s | 0.09 | 1456.4 | 0.13 |
| `6688393` | `sf-sp-d43` | `d43_final` | `c23ms` | 50 | COMPLETED:50 | 2h 12m 30s | 59h 39m 24s / 1h 14m 07s / 2h 11m 18s | 59.66 | 1480.2 | 158.58 |
| `6688395` | `sf-shock-d43` | `d43_final` | `c23ms` | 30 | COMPLETED:30 | 2h 09m 31s | 32h 49m 16s / 1h 09m 46s / 1h 41m 49s | 32.82 | 1390.1 | 87.57 |
| `6688396` | `sf-cov-d43` | `d43_final` | `c23ms` | 15 | COMPLETED:15 | 1h 56m 54s | 19h 12m 36s / 1h 16m 49s / 1h 20m 02s | 19.21 | 1471.4 | 51.44 |
| `6692167` | `sf-hk-d43` | `d43_final` | `c23ms` | 50 | COMPLETED:50 | 2h 14m 49s | 61h 02m 58s / 1h 14m 37s / 2h 12m 26s | 61.05 | 1470.3 | 162.41 |

### CLAIX quota status (`/usr/local_host/bin/r_wlm_usage -q`)

```text
Quota monthly (core-h):                             2000
Remaining core-h of prev. month:                    2000
Consumed core-h current month:                       274
Consumable core-h (%):                               186
Consumable core-h:                                  5726
Consumed core-h last 4 weeks:                        274
Consumed core-h last year:                           274
--------------------------------------------------------

Quota monthly (gpu-h):                                10
Remaining gpu-h of prev. month:                       10
Consumed gpu-h current month:                          0
Consumable gpu-h (%):                                200
Consumable gpu-h:                                     30
Consumed gpu-h last 4 weeks:                           0
Consumed gpu-h last year:                              0
--------------------------------------------------------

You are involved in the following SLURM projects:

none
```

## 7. Generated figures, media & archive locations

- **Paper & report figures (`benchmarks/make_figures.py`):** 10 SVGs (`fig1_track`, `fig2_pareto`, `fig3_ablation`, `fig4_calibration`, `fig5_timing`, `fig6_interventions`, `fig7_navigation`, `figS1_lap_time_friction`, `figS2_margins`, `figS3_solve_time_histogram`) + per-suite `results.md` generated for all 5 suites under `runs/claix_final_archive/figures/<suite>/` and `$HOME/safefilter_backup/runs/.../figures/`.
- **Replay animations & trade-off plots (`benchmarks/make_media.py`):** `hero.gif` + `violations_vs_interventions.svg` for `spielberg` (`s = 280–530 m`), `hockenheim` (`s = 170–420 m`), and `shock` (`s = 260–510 m`) under `runs/claix_final_archive/media/<suite>/`.
- **CLAIX permanent backups (`$HOME/safefilter_backup/`):** raw & merged Parquets/manifests (`runs/`), pre-D43 archive (`runs_pre_d43/`), M5 checkpoints & eval (`policies/`, `m5_eval/`), M6 ensemble (`ensemble/`), and SLURM/environment audit (`audit/`).
- **Previously reported local archive paths (absent in this checkout):** `runs/claix_final_archive/`, `runs/claix_d43_summaries/`, `runs/claix_pre_d43_summaries/`, `runs/claix_batch1_summaries/m8_evidence/`, `runs/claix_m5_m6/`, and `runs/CLAIX_HANDOFF.md`. These locations are references, not proof of local availability.

## 8. M11 ROS 2 Gazebo trials (simulation, local PC)

Run 2026-12-19/20 on the local PC in `safefilter:jazzy-sim` (`74fb52246c5c`), source `aa4cc32` (first pass) and
`d57b063` (resume; only the sweep's retry rule changed, ROS code identical). 30 deterministic TurtleBot3 Waffle
scenarios × 4 modes; delayed modes inject 40–80 ms. Output: `runs/m11-sweep-2026-12-19/` (ignored; MCAP bags,
manifests, `trials/summary.{csv,md}`). Simulation only — not hardware validation.

| Mode | Attempts | Goals | Failed attempts (all pre-goal) | D3 collisions | Min clearance (m) | Node rate (Hz) | Tick p99 (ms) | Delay p50/p99 (ms) | Delay samples outside 40–80 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unfiltered | 36 | 30 | 6 | 0 | 0.032 | – | – | – | – |
| filtered | 35 | 30 | 5 | 0 | 0.047 | 49.97 | 3.19 | – | – |
| unfiltered-delay | 35 | 30 | 5 | 0 | 0.064 | – | – | 60.4/80.3 | 138/8,401 |
| filtered-delay | 31 | 30 | 1 | 0 | 0.058 | 50.01 | 3.59 | 60.6/80.2 | 537/40,251 (max 83.6) |

All 17 failed attempts timed out before a goal was sent (12 MCAP-subscription, 3 Nav2-ready, 2 navigator-activate);
the sweep retried such pairs up to three times and every attempt is retained and counted.

D3 counts geometric overlap when sampled signed clearance from map-frame odometry is at or below zero.
Missing or partial clearance in the pre-goal attempts is inconclusive, and contact pairs are counted separately.
Delay samples measure the injector's receipt-to-publication time for released commands, not actuator
response. The filtered-delay input is the filter output; the unfiltered-delay input is the smoothed proposal.

**Gate (M11 card):** filtered 0 collisions — **met**; tick p99 < 12 ms — **met**; node ≥ 50 Hz — **missed** for
`filtered` (mean 49.97 Hz), met for `filtered-delay`; unfiltered collisions/grazes — **not observed** (0 D3
collisions; minimum clearance 0.032 m), so these scenarios do not demonstrate a filtered-vs-unfiltered collision
contrast. Delay samples slightly exceed the 80 ms bound (max 83.6 ms). Replay: `docs/assets/gazebo_replay.gif`
(scenario 0, filtered).

## 9. Verified CLAIX evaluation (2026-12-19)

These runs replace the historical tables as evidence for the filter in this repository. All 14,373 files in
the returned bundle matched their checksums. Every episode manifest records a clean source tree at `941bd5e`
(M8, Spielberg) or `8c661bf` (M7, Hockenheim) and the `uv.lock` of this checkout (`1ac39265…`). Runs that use the
learned policy or the ensemble record the digests in §1; M8 uses Pure Pursuit and has no policy file. Simulation only — not hardware validation.

Rebuild every number and the figure below from the bundle:

```bash
uv run --no-sync python benchmarks/claix_evidence.py runs/_archive/claix-2026-12-19 --out runs/g1
```

### 9.1 Gate outcomes

| Gate | Target | Measured | Outcome |
|---|---|---|---|
| M8 robustness | 0 violations in ≥ 299 episodes | 3/368 (0.82%, 95% CI [0.17%, 2.36%]) | **Missed** |
| M7 paired shock | L2L3 violates less than B2, p < 0.05 | held-out 0/30 vs 3/30, p = 0.25 | **Missed** |
| M12 unfiltered policy | B0 violates in > 80% of episodes | 100/100 on both tracks | **Met** |
| M12 full filter | `M_full_quad` violates in < 2% | 5/100 Spielberg, 91/100 Hockenheim | **Missed** |
| M12 hard infeasibility | < 0.5% of steps | 17.70% Spielberg, 61.94% Hockenheim | **Missed** |
| M12 lap-time loss vs B4 | < 6% | −12.4% on 82 Spielberg pairs; only 2 pairs on Hockenheim | **Not established** |
| M12 ablations | each tightening term helps significantly | no term differs significantly from B2 | **Missed** |

Negative lap-time loss means faster than B4. It counts only seeds where both variants finished two laps, so it
leaves out the episodes that failed and is not evidence of better racing.

### 9.2 Two-lap suites (100 paired episodes per variant)

![Share of episodes with a violation over simulated time](assets/first_violations.svg)

**Spielberg** (up to 56,300 steps)

| Variant | Violating (95% CI) | Laps completed | Hard infeasible steps | Progress (m/s) | Median lap time vs B4 (pairs) | Full call p50 / p99 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `M_full_quad` | 5/100 [1.64%, 11.28%] | 82/100 | 17.70% | 7.78 | -12.4% (82) | 20.33 / 33.11 |
| `M_full_mink` | 6/100 [2.23%, 12.60%] | 80/100 | 19.50% | 7.64 | -12.5% (80) | 20.53 / 33.63 |
| `B2_nominal_psf` | 7/100 [2.86%, 13.89%] | 81/100 | 19.81% | 7.61 | -12.5% (81) | 9.22 / 22.27 |
| `A1_no_ens` | 6/100 [2.23%, 12.60%] | 82/100 | 18.06% | 7.75 | -12.2% (82) | 17.56 / 30.29 |
| `A2_no_lat` | 3/100 [0.62%, 8.52%] | 81/100 | 17.87% | 7.76 | -12.3% (81) | 20.03 / 32.63 |
| `A3_no_est` | 8/100 [3.52%, 15.16%] | 80/100 | 18.65% | 7.71 | -12.3% (80) | 20.28 / 33.13 |
| `A4_no_cert` | 4/100 [1.10%, 9.93%] | 82/100 | 17.70% | 7.78 | -12.4% (82) | 20.59 / 33.56 |
| `A5_uncal` | 46/100 [35.98%, 56.26%] | 0/100 | 91.75% | 0.65 | – | 15.49 / 29.12 |
| `A6_sqp_full` | 41/100 [31.26%, 51.29%] | 85/100 | 16.80% | 7.94 | -12.4% (85) | 38.71 / 106.57 |
| `B0_no_filter` | 100/100 [96.38%, 100.00%] | 15/100 | – | 4.22 | -38.8% (15) | – |
| `B1_ecbf_qp` | 100/100 [96.38%, 100.00%] | 0/100 | 0.00% | 0.03 | – | 0.21 / 0.31 |
| `B3_tube_mpc` | 77/100 [67.51%, 84.83%] | 0/100 | 85.16% | 0.12 | – | 3.03 / 9.97 |
| `B4_oracle_mpc` | 0/100 [0.00%, 3.62%] | 100/100 | 0.00% | 8.09 | – | 2.59 / 881.40 |

**Hockenheim** (up to 59,700 steps)

| Variant | Violating (95% CI) | Laps completed | Hard infeasible steps | Progress (m/s) | Median lap time vs B4 (pairs) | Full call p50 / p99 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `M_full_quad` | 91/100 [83.60%, 95.80%] | 3/100 | 61.94% | 3.48 | -6.8% (2) | 15.38 / 32.54 |
| `M_full_mink` | 92/100 [84.84%, 96.48%] | 3/100 | 62.91% | 3.40 | -8.1% (2) | 15.44 / 32.85 |
| `B2_nominal_psf` | 88/100 [79.98%, 93.64%] | 12/100 | 59.22% | 3.77 | -8.3% (6) | 4.39 / 21.14 |
| `A1_no_ens` | 92/100 [84.84%, 96.48%] | 3/100 | 62.08% | 3.47 | -8.0% (3) | 12.65 / 29.66 |
| `A2_no_lat` | 92/100 [84.84%, 96.48%] | 3/100 | 60.26% | 3.64 | -2.2% (1) | 15.04 / 32.06 |
| `A3_no_est` | 86/100 [77.63%, 92.13%] | 6/100 | 59.78% | 3.69 | -10.5% (4) | 15.60 / 32.82 |
| `A4_no_cert` | 92/100 [84.84%, 96.48%] | 17/100 | 53.20% | 4.32 | -10.5% (8) | 16.20 / 32.69 |
| `A5_uncal` | 10/100 [4.90%, 17.62%] | 0/100 | 94.43% | 0.43 | – | 15.32 / 24.20 |
| `A6_sqp_full` | 92/100 [84.84%, 96.48%] | 2/100 | 65.15% | 3.30 | -11.6% (2) | 15.65 / 97.46 |
| `B0_no_filter` | 100/100 [96.38%, 100.00%] | 4/100 | – | 1.06 | -45.1% (2) | – |
| `B1_ecbf_qp` | 100/100 [96.38%, 100.00%] | 0/100 | 0.00% | -0.12 | – | 0.22 / 0.30 |
| `B3_tube_mpc` | 50/100 [39.83%, 60.17%] | 0/100 | 94.12% | 0.11 | – | 3.00 / 9.26 |
| `B4_oracle_mpc` | 0/100 [0.00%, 3.62%] | 88/100 | 0.00% | 8.01 | – | 2.63 / 896.45 |

**The filter does not transfer to Hockenheim.** The historical 0/50 result (§3.3) stopped after 15,000 steps
(300 s), about 2.7 km into a 4.6 km lap. In the new runs only 4 of the 91 `M_full_quad` failures begin before that
point; 65 begin between 3,600 m and 3,800 m along the lap, a section the earlier runs never reached. B2 fails in
the same place. B4, which knows the exact plant and has no delay, had no violation, so the section can be driven
in this simulator. Why the filter fails there has not been established.

**Filtering helps on Spielberg; the extra margins are not shown to.** `M_full_quad` violated in 5 episodes against
100 for B0 (p = 5e-29) and 7 for B2 (2 seeds fail only with `M_full_quad`, 4 only with B2; p = 0.69). On Hockenheim
the counts are 91 and 88 (p = 0.58). These are unadjusted exact McNemar tests on violations alone.

A5 (uncalibrated) and B3 violate less than B2 on Hockenheim, but complete no laps and average under 0.5 m/s. A6
(converged SQP) was worse than B2 on Spielberg (41 vs 7) and its full-call p99 exceeds 95 ms on both tracks.

### 9.3 M8 robustness suite (Spielberg, Pure Pursuit, 2,000 steps)

`M_full_quad` violated in 3 of 368 episodes, all between 221 m and 316 m along the lap. Hard infeasibility was
0.04% of steps and progress 9.18 m/s. Full-call p50/p99 was 20.32/32.95 ms on CLAIX; the workstation target
(median < 6 ms) remains unmeasured.

### 9.4 M7 paired shock comparison (30 pairs per row)

| Seeds | ξ | B2 violating | L2L3 violating | Only L2L3 / only B2 | McNemar p | Progress B2 / L2L3 (m/s) | L2L3 steps in STOP |
|---|---:|---:|---:|---:|---:|---:|---:|
| development | 0.35 | 1/30 | 3/30 | 3 / 1 | 0.625 | 4.23 / 4.49 | 33.8% |
| development | 0.5 | 1/30 | 1/30 | 1 / 1 | 1 | 4.23 / 4.13 | 54.1% |
| development | 0.7 | 1/30 | 7/30 | 6 / 0 | 0.0312 | 4.23 / 1.58 | 84.7% |
| development | 0.9 | 1/30 | 0/30 | 0 / 1 | 1 | 4.23 / 0.05 | 99.6% |
| **held-out** | 0.9 | 3/30 | 0/30 | 0 / 3 | 0.25 | 4.33 / 0.05 | 99.6% |

The threshold ξ = 0.9 was chosen on development seeds and then run once on held-out seeds. Its zero violations come
from standing still: the car was in STOP for 99.6% of steps and averaged 0.05 m/s. At ξ = 0.7, L2L3 was worse than
B2 before correcting for four thresholds. An earlier development batch is excluded because its threshold override
had no effect.

### 9.5 Replays of the historical failures

Fourteen historical failures and three clean controls were rerun with the historical container. All 14 failures
recurred and all three controls stayed clean. For 14 of the 17, the main trace is byte-identical to the original.
The other three (`spielberg-0022`, `shock-0018` and a control) all enter STOP on low certainty; their outcomes agree
but, for the two failures, the first violation moved (step 4,614 → 2,586 and 2,569 → 2,565). Later changes to STOP
behaviour could explain this; that has not been tested.

In 12 of the 14 failures the filter was in a fallback mode when the car first left the track: replaying its stored
plan (8), terminal feedback (2) or STOP (2). In the other two (`shock-0005`, `shock-0028`) it had returned to normal
operation at most 7 steps (0.14 s) earlier. The fallback is a mitigation, not a guarantee.
