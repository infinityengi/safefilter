# safefilter

Uncertainty-aware **predictive safety filter** for learned and scripted planners: acados
(SQP-RTI + HPIPM) with constraint tightening from a calibrated ensemble, measured latency
and state-estimator covariance.

> **Status: v0.1.0 research preview.** Historical benchmark provenance and release
> gates are still being verified. See the [results](results.md) and [roadmap](roadmap/STATUS.md).

- New here? [Getting started](GETTING_STARTED.md)
- Evaluation: [Benchmark results](results.md)
- Python interface: [API reference](api/core.md)
- Design: [specification](design/spec.md) · [decisions](design/decisions.md)
- Background: [research guide](research/guide.md)

## First simulation

![Paired replay on a synthetic smoke-test circle](assets/smoke_replay.gif)

This short paired run demonstrates the simulation pipeline, not relative safety.
[Run it yourself](GETTING_STARTED.md#6-create-a-smoke-test-replay).

## Historical benchmark highlights (Demo 1)

These visualizations are from reported historical simulations; their provenance has
not yet been reconciled with this checkout.

![Spielberg replay: unfiltered SAC vs. safefilter](assets/hero_spielberg.gif)

| Track traces (Spielberg) | Filter timing breakdown |
|---|---|
| ![Paired track traces on Spielberg](assets/fig1_track.svg) | ![Filter timing breakdown and solve CDF](assets/fig5_timing.svg) |

| Violations vs. interventions | Residual ensemble calibration |
|---|---|
| ![Violations vs. interventions](assets/violations_vs_interventions_spielberg.svg) | ![Residual ensemble reliability](assets/ensemble_reliability.svg) |
