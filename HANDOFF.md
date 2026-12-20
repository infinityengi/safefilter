# SafeFilter handoff
Updated: 2026-12-20 00:59 UTC | HEAD before advantage closeout: 0ef6d72
Plan: docs/roadmap/EXECUTION_PLAN.md (ledger is the state)

## Last session
- Done: E3–E6 simulation candidate (report, slides, reel) at `dd9e822`.
- Advantage study complete: differential-drive mechanism and held-out brake
  comparison measured from frozen source `56daa63`; archived M11 comparison
  measured with reviewed source `0ef6d72`. See
  `docs/superpowers/plans/2026-12-20-safefilter-advantage.md` and the sealed
  receipt `runs/advantage-20261220T004723Z/`. No new Gazebo stress trial.
- Blocked: user reports CLAIX is running; no returned archive exists yet.
  G1 still waits for transfer (O1). O2–O7 remain owner actions.

## Next
- No eligible release row. Once CLAIX completes, transfer the manifests, outputs,
  logs and checksum list using `slurm/RUNBOOK.md` to `runs/_archive/claix-<date>/`
  and start G1 only after checking the returned data.

## Gates at HEAD
- Advantage: host 424 passed / 143 skipped; strict docs pass; native
  differential-drive summaries rebuild byte-for-byte; reviewed bag totals
  reconcile. Prior E6 Docker and Jazzy gates remain recorded in the ledger.

## Notes the next session must know (max 5 bullets)
- Use `ros-reviewed/`, not the initial `ros/` extraction in the advantage
  receipt. The M11 gate still missed 50 Hz and 80 ms, with no demonstrated
  collision reduction.
- For the Jazzy container, explicitly `cd /ws/safefilter` in the login shell.
  Keep simulation runs network-isolated and build colcon into a fresh run directory.
- The pendrive `E:\safefilter-claix-2026-12-19` previously passed all 50
  checksums. Historical results remain unverified pending archive recovery.
- Never push, publish, tag, or set a STATUS milestone to `done` on the owner's behalf.
