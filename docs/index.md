# safefilter

Uncertainty-aware **predictive safety filter** for learned and scripted planners: acados
(SQP-RTI + HPIPM) with constraint tightening from a calibrated ensemble, measured latency
and state-estimator covariance.

> **Status: v0.1.0 research preview, simulation only.** The full filter left the track in 5 of 100
> two-lap episodes on Spielberg and 91 of 100 on Hockenheim; most project targets were missed. See the
> [verified results](results.md#9-verified-claix-evaluation-2026-12-19) and [roadmap](roadmap/STATUS.md).

- New here? [Getting started](GETTING_STARTED.md)
- Evaluation: [Benchmark results](results.md)
- Python interface: [API reference](api/core.md)
- Design: [specification](design/spec.md) · [decisions](design/decisions.md)
- Background: [research guide](research/guide.md)
- Release materials: [Technical report (PDF)](assets/report.pdf) · [Slides (PDF)](assets/slides.pdf) · [Simulation reel (MP4)](assets/demo.mp4)

## First simulation

![Paired replay on a synthetic smoke-test circle](assets/smoke_replay.gif)

This short paired run demonstrates the simulation pipeline, not relative safety.
[Run it yourself](GETTING_STARTED.md#6-create-a-smoke-test-replay).

## Racing results (Demo 1)

![Share of episodes with a violation over simulated time on both tracks](assets/first_violations.svg)

The filter helps on Spielberg but fails on most Hockenheim episodes, in a section that earlier,
shorter runs never reached. [Full results](results.md#9-verified-claix-evaluation-2026-12-19).

## Local Gazebo sweep (Demo 2)

![Filtered Gazebo replay showing odometry and the local costmap](assets/gazebo_replay.gif)

All planned scenario–mode goals were reached after retries. Neither arm had
a measured collision, and the no-delay filtered mode missed the update-rate
target. See the [local Gazebo results](results.md#8-m11-ros-2-gazebo-trials-simulation-local-pc).

## Historical benchmark highlights (Demo 1)

These pictures come from older simulations that have not been fully verified. Use the
results above for conclusions.

![Spielberg replay: unfiltered SAC vs. safefilter](assets/hero_spielberg.gif)

| Track traces (Spielberg) | Filter timing breakdown |
|---|---|
| ![Paired track traces on Spielberg](assets/fig1_track.svg) | ![Filter timing breakdown and solve CDF](assets/fig5_timing.svg) |

| Violations vs. interventions | Residual ensemble calibration |
|---|---|
| ![Violations vs. interventions](assets/violations_vs_interventions_spielberg.svg) | ![Residual ensemble reliability](assets/ensemble_reliability.svg) |
