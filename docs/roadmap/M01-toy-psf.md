# M1 — Toy predictive safety filter

**Goal:** first working `SafetyFilter` end to end on a double integrator: acados backend,
box constraints, standstill-style terminal set, pass-through, backup supervisor skeleton.

**Prerequisites:** M0.
**Context:** spec §2 (filter problem), §3 (architecture, API), §8 (backup), §12 (tunable
defaults), `.claude/skills/acados-ocp`.

## Files
- `src/safefilter/models/double_integrator.py` — `DynamicsModel` (CasADi expr + NumPy RK4)
- `src/safefilter/constraints/box.py` — state/input boxes with gradients
- `src/safefilter/constraints/terminal.py` — terminal set (invariant set for the double integrator) + sampled check
- `src/safefilter/solvers/acados_backend.py` — `AcadosSolverBackend` (codegen once, per-stage
  `set`, warm start + shift, status → `ReasonCode`)
- `src/safefilter/solvers/casadi_backend.py` — IPOPT reference (lets host CI test logic without acados)
- `src/safefilter/backup/supervisor.py` — modes 0–3, K-consecutive-solve recovery
- `src/safefilter/filter.py` — replace the `NotImplementedError` stubs
- tests: `tests/unit/test_double_integrator.py`, `tests/unit/test_supervisor.py`,
  `tests/property/test_passthrough.py`, `tests/integration/test_toy_psf.py`,
  `tests/integration/test_backend_agreement.py` (CasADi vs acados, spec §11.5)

## Steps
1. Model + RK4; unit-test against the analytic solution.
2. CasADi backend first (simple, host-testable), then the acados backend with the same Protocol.
3. Filter loop: build the problem once in `__init__`; `filter()` only updates x0, u_plan
   reference, margins (zeros for now) and solves. Fill `FilterResult` fully.
4. Supervisor: mock solver failures (status 1/2/4, NaN, deadline) → correct mode and reason.
5. Closed loop: an unsafe "accelerate to the wall" policy plus the filter, many random starts.

## Agent gate
```bash
make verify-host
make test ARGS="tests/integration/test_toy_psf.py -m acados"
```
`test_toy_psf.py` must assert: **10⁴ random feasible starting states → 0 violations in
200 steps** (vectorise or reuse one solver; use `--runslow` for the 10⁴ version and 500 in
the default run), and **inputs that are already safe pass through within 1e-6**.
`test_backend_agreement.py` (`@pytest.mark.acados`) must assert that the CasADi/IPOPT and
acados backends return the same `u_safe` within **1e-4** (absolute, after clipping to the
input box) on 200 seeded random states and proposals.

## Evidence gate
n/a (the agent gate is the full test). Status ends as `agent-done`.

## Done when
- [ ] Gate commands pass; no `NotImplementedError` left in `filter.py`
- [ ] `FilterResult.solve_time_s` populated from acados `time_tot`
- [ ] Supervisor transitions covered by unit tests (all four modes)

## Out of scope
Tightening (M7–M8), vehicle models (M2), learning.

## Pitfalls
- Pass-through within 1e-6 needs a tight QP tolerance and `ε_x` small; test with an input
  well inside the safe set. **Verified in M0:** HPIPM (interior point) stays slightly inside an
  active input bound (demand 1.0 at `ubu = 1` gave 0.9983), so clip `u_plan` to the input box
  before comparing, or treat at-bound inputs separately.
- Start from `tests/integration/test_acados_minimal.py`: it is a working double-integrator PSF.
- One acados solver per unique name; generate into `tmp_path` in tests.
- The start state must itself be safely recoverable, otherwise "0 violations" is impossible.
  Sample starts from inside the terminal set's backward-reachable set (check with the filter
  at t=0, discard infeasible starts and report how many were discarded).
