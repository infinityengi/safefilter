# SafeFilter handoff
Updated: 2026-12-24 | HEAD: see git log | Tree: clean
Plan: `docs/roadmap/EXECUTION_PLAN.md` (ledger is the state)

## Last session
- Done: O1, G1. CLAIX bundle verified (14,373 files) and published in
  `docs/results.md` §9, README, STATUS, report and slides.
- Blocked: none for the agent. O2-O7 are owner actions.

## Next
- No eligible agent row. The owner pushes, then checks the docs site (O2).

## Gates at HEAD
- verify-host: 424 passed, 144 skipped | verify (Docker) and colcon: not rerun
  for G1 (no `src/` or ROS change) | docs: ok | PDFs: 3 and 9 pages

## Notes the next session must know
- `M_full_quad` violated in 5/100 Spielberg and 91/100 Hockenheim two-lap
  episodes. M7, M8 and most M12 targets were missed. Do not rerun or retune on
  these seeds to chase a pass.
- Open question: 65 of 91 Hockenheim failures start 3,600-3,800 m into the lap.
  The cause is unknown. A fix needs fresh seeds.
- Evidence: `runs/_archive/claix-2026-12-19/` (read-only). Rebuild with
  `benchmarks/claix_evidence.py`. PDF build: `runs/build-pdf.sh` inside
  `safefilter:tex-release-complete`.
- `results/`, `original/` and raw logs exist only on CLAIX `$WORK`, which has no
  backup, and were not checked here.
- Never push, tag, publish or set STATUS `done`.
