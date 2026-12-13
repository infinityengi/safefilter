# M8 — Latency and estimator tightening

**Goal:** delay compensation (input-buffer replay over a local delay bound), latency
residual margin, EKF-covariance tube; combine all three sources.

**Prerequisites:** M7.
**Context:** spec §4.3 (latency, sensing), §7 (sources b, c, combination), §11.2.

## Files
`src/safefilter/estimation/{delay.py,latency_tracker.py}`,
`src/safefilter/tightening/{latency.py,estimator.py}`, combination in `combine.py`;
property tests (margins monotone in delay; zero delay ⇒ zero latency margin).

## Agent gate
```bash
make verify
uv run --extra bench python benchmarks/run_mc.py experiment=m8_smoke   # delay 0–60 ms
```

## Evidence gate (workstation / CLAIX)
- **0 violations in ≥ 299 episodes** with injected delay (⇒ < 1 % at 95 % confidence)
- covariance mis-scaling ×{0.5, 1, 2} stress test reported
- full step timing p50 < 6 ms on the workstation (build plan Phase 3)

## Pitfalls
State is already predicted over τ̂: margin only the **residual** delay. Use a local delay
bound, never one large worst case. Use receipt timestamps, not publish timestamps.
