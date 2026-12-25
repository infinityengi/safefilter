# SafeFilter handoff
Updated: 2026-12-24 | HEAD: see git log | Tree: clean
Plan: `docs/roadmap/EXECUTION_PLAN.md` (ledger is the state)

## Last session
- Done: O1, G1. CLAIX bundle verified (14,373 files) and published in
  `docs/results.md` §9, README, STATUS, report and slides.
- Blocked: none for the agent. O2-O7 are owner actions.

## Next
- No eligible agent row. PR #1 is merged and the docs site is live.
- CI failed on `main` because `test_advantage.py` needs pandas. Branch
  `fix/ci-pandas` fixes it; the owner pushes and merges it.

## Gates at HEAD
- Docker (`safefilter:claix`), run in parts: all pass except
  `test_mc_drives_ten_steps_with_frozen_sac` (SAC checkpoint hash), which also
  fails without the branch's change. colcon: not rerun (no ROS change) | docs: ok | PDFs: 3 and 9 pages

## Notes the next session must know
- `M_full_quad` violated in 5/100 Spielberg and 91/100 Hockenheim two-lap
  episodes. M7, M8 and most M12 targets were missed. Do not rerun or retune on
  these seeds to chase a pass.
- 65 of 91 Hockenheim failures start 3,600-3,800 m into the lap. Replays point to
  the plant's steering lag, which the model lacks. Branch
  `feat/steering-lag-model` (local, not pushed) adds it as an option, off by
  default (D46). Keep it off: the 9/9 cars on track at 7.5 m/s relied partly on
  solver failures, which made the car follow stored plans back to the middle.
- Cause of those failures: chattering at the 0.5 m terminal limit, because the
  force-change weight is only 1e-5. 1e-3 fixes the solver, but then all 9 cars
  cross the edge by up to 0.2 m: the ~3 cm margin is too thin. Trial weight plus
  0.3 m margin at free speed: 0/9 off. Not in `src/`. Details: private PLAN.md §2.
- Then other corners and fresh seeds.
- Local data was moved out of `runs/` into the owner's archive folder
  `safefilter-archive-2026-12-24` (next to the repo). Its README has restore steps
  for the CLAIX evidence, policies, ensemble and Gazebo runs.
- `results/`, `original/` and raw logs exist only on CLAIX `$WORK`, which has no
  backup, and were not checked here.
- Never push, tag, publish or set STATUS `done`.
