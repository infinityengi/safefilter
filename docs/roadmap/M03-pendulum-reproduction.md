# M3 — Reproduce the Wabersich–Zeilinger pendulum

**Goal:** credibility check. Reproduce the PSF paper's inverted-pendulum example with the
library's own filter before touching racing.

**Prerequisites:** M1.
**Context:** spec §1.2 (claims), §2, §5; Wabersich & Zeilinger 2021 (arXiv:1812.05506).

## Setup (guide)
Pendulum, sampling `h = 0.02 s`, horizon `N = 50`, angle constraint −90°…190°
(allowed region in the paper's convention), input `|u| ≤ 0.7`, standstill/upright terminal
set as in the paper. An unsafe policy (e.g. an aggressive swing-up or random-excitation
controller) that violates without the filter.

## Files
`src/safefilter/models/pendulum.py`, `examples/pendulum_psf.py`,
`tests/integration/test_pendulum_reproduction.py`, `docs/` figure (optional).

## Agent gate
```bash
make test ARGS="tests/integration/test_pendulum_reproduction.py -m acados --runslow"
```
- [x] Unfiltered policy violates constraints in **117 of 200 rollouts** (seeds 0–199).
- [x] Filtered policy has **0 violations over the same 200 seeds**.
- [x] Pass-through when the policy is safe.

## Evidence gate
n/a → `agent-done`.

## Pitfalls
- Check the paper for the exact angle convention before coding the constraint.
- Record any deviation from the paper's setup in the test docstring and in `decisions.md`.
