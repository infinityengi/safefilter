# M2 — Vehicle models, track loader, racing plant

**Goal:** the physics used by Demo 1: kinematic + dynamic single-track (linear and
Pacejka tyres), the mismatched Fiala plant at 500 Hz, the TUMFTM track loader with a C²
spline and Frenet projection, and the EKF.

**Prerequisites:** M0 (independent of M1; can run in parallel).
**Context:** spec §4 (models, parameters, sensing), §5, build-plan Phase 1.

## Files
- `src/safefilter/models/{kinematic_bicycle.py,dynamic_bicycle.py,tyres.py}`
- `src/safefilter/models/track.py` — load CSV (`x_m,y_m,w_tr_right_m,w_tr_left_m`),
  periodic cubic spline, curvature, Frenet `(s, n, μ)` ↔ Cartesian
- `src/safefilter/sim/{plant.py,sensors.py}` — Fiala combined slip, load transfer, steering
  lag + rate limit, FIFO delay + jitter, 500 Hz RK4
- `src/safefilter/estimation/ekf.py` — 6-state EKF at 50 Hz
- `benchmarks/fetch_tracks.py` — download Spielberg, Hockenheim, Nuerburgring, Catalunya from
  `TUMFTM/racetrack-database` at a pinned commit; verify SHA256; write `data/tracks/`
- tests: unit + property (Hypothesis) for each

## Agent gate
```bash
uv run python benchmarks/fetch_tracks.py   # writes data/tracks/*.csv, verifies hashes
make verify-host
```
Tests must assert (guide + plan):
- RK4 vs `scipy.integrate.solve_ivp` (rtol 1e-10) **< 1e-6** over a 1 s trajectory
- track widths at spline knots **match the CSV**; Frenet round-trip error **< 1 mm**
- Fiala force continuous across the sliding transition (numerical check)
- **zero NaNs over 100 random rollouts** (including near-zero speed)
- CasADi Jacobians `∂f/∂x`, `∂f/∂u` match central finite differences of the NumPy model
  (relative error **< 1e-5**) at 100 random states, both tyre models (spec §11.5)
- EKF position RMSE **< 0.15 m** at 50 Hz on a nominal lap

## Evidence gate
n/a → `agent-done`.

## Out of scope
gymnasium env (M4), RL (M5). Commit no track CSVs (licence: LGPL-3.0; D12).

## Pitfalls
- The dynamic model divides by `v_x`: blend to kinematic below 1.2 m/s (spec §12).
- Track files are closed loops: make the spline periodic and handle the `s` wrap-around.
- Pin the TUMFTM commit SHA in `fetch_tracks.py`; tests that need tracks are skipped when
  `data/tracks/` is missing (and CI fetches them first).
