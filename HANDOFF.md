# SafeFilter handoff
Updated: 2026-12-20 00:16 UTC | HEAD before final E6 review fixes: 04f8b16
Plan: docs/roadmap/EXECUTION_PLAN.md (ledger is the state)

## Last session
- Done: E3–E6. The simulation candidate includes `docs/assets/report.pdf`
  (3 pages), `slides.pdf` (9 pages) and `demo.mp4` (19 s). The ledger contains
  their build commands. A single phase review's five findings were addressed.
- Advantage plan: reconciled 137 existing M11 attempts and recorded paired
  navigation log durations in `runs/advantage-20261220T000824Z/baseline.md`
  and the plan. No new simulation or benefit claim. Paired clearance needs
  bag extraction; the Phase 2 mechanism runner is not implemented.
- Blocked: G1 waits for owner CLAIX data (O1). O1–O7 remain open.

## Next
- No eligible release row. Owner runs `slurm/RUNBOOK.md` on CLAIX and transfers
  the verified outputs to `runs/_archive/claix-<date>/`; then G1 can proceed.
- If separately pursuing the advantage study, freeze the protocol and run
  phases 0, 2 and 5 of `docs/superpowers/plans/2026-12-20-safefilter-advantage.md`
  before considering the optional braking comparison or bag reanalysis.

## Gates at HEAD
- Host: 400 passed / 143 skipped; Docker: 519 passed / 24 skipped / 6 known
  acados warnings; fresh Jazzy colcon: 27 tests, no failures or skips; strict
  docs: no issues. E6 receipts are in `runs/`.

## Notes the next session must know (max 5 bullets)
- M11 evidence: `runs/m11-sweep-2026-12-19/`; gate partly missed at 49.97 Hz
  without delay; zero observed collision contrast and 83.6 ms max injector delay.
- For the Jazzy container, explicitly `cd /ws/safefilter` in the login shell.
  Keep simulation runs network-isolated and build colcon into a fresh run directory.
- The pendrive `E:\safefilter-claix-2026-12-19` previously passed all 50
  checksums. Historical results remain unverified pending archive recovery.
- Never push, publish, tag, or set a STATUS milestone to `done` on the owner's behalf.
