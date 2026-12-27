# SafeFilter handoff
Updated: 2026-12-27 | HEAD: on `feat/solver-deadline` (on top of `docs/safety-test-8808`, not pushed) | Tree: clean except `deep-research/` (owner's, untracked)
Plan: `docs/roadmap/EXECUTION_PLAN.md` (ledger is the state)

## Last session
- Done: checked the deep-research report against the code; ran and recorded the large safety test (D49).
- PR #3 (steering lag, D46-D49) is merged into `main` and CI passes there. PR #2 is still open, but its pandas fix is on `main`.
- Blocked: none for the agent. O2-O7 are owner actions.

## Next (proposed, owner has not approved the order)
1. Deadline (D50) is built and passed calibration. Next: its validation, `runs/deadline-val`, master 9909, rule fixed in
   `docs/private/PLAN.md`. 1,000 drives, about 7-8 h with two workers: `bash task.sh 0 2` and `bash task.sh 1 2` with
   `TMPDIR=$PWD/scratch`, then `check.py`. Keep the PC otherwise idle. Started 2026-12-27 16:59 as user services
   `sf-deadline-0` and `sf-deadline-1`, because systemd-oomd kills workers started inside the app.
2. Log ensemble certainty instead of letting it trigger STOP.
3. Test an EKF residual alarm offline on existing drive logs; drop it if AUROC is below 0.75.
4. Test friction 0.4-0.6 before building a grip estimator.
5. Test on a vehicle model not written here (CommonRoad, BSD). Then one large paired benchmark; CLAIX only there.

## Gates at HEAD
- Docker (`safefilter:claix`), run in parts: all pass except
  `test_mc_drives_ten_steps_with_frozen_sac` (SAC checkpoint hash), which also
  fails without the branch's change. Rerun on 2026-12-27 for D50: 669 passed, that one failure, 5 skipped. colcon: not rerun (no ROS change) | docs: ok | PDFs: 3 and 9 pages

## Notes the next session must know
- `M_full_quad` violated in 5/100 Spielberg and 91/100 Hockenheim two-lap
  episodes. M7, M8 and most M12 targets were missed. Do not rerun or retune on
  these seeds to chase a pass.
- 65 of 91 Hockenheim failures start 3,600-3,800 m into the lap. Replays point to
  the plant's steering lag, which the model lacks. Branch
  `feat/steering-lag-model` (merged in PR #3) adds it as an option, off by
  default (D46). Keep it off: the 9/9 cars on track at 7.5 m/s relied partly on
  solver failures, which made the car follow stored plans back to the middle.
- Fixed on the same branch, still off by default: force-change weight 1e-3 with the
  option on, plus `lateral_margin_rate` (use 0.5). Fresh seeds (master 3202),
  Hockenheim and Nuerburgring: 0/10 cars off or stuck, against 7/10 with the option
  off. Solver failures are still 3% (target 0.5%). Do not retune on master 3202.
  Those 10 cars are 5 vehicles on 2 tracks, none with friction below 0.75.
- Cause of the 3%: iterations cut short on the terminal limits, not infeasible. Trial, not in
  `src/`: aim 0.1 mm inside the terminal box, residual 1e-4, damping 1e-3 gives 0.2%.
- Low-friction spins fixed on the same branch (D47), off by default: set `planning_friction` 0.65
  with the lag option. Master 4404 bends: 0/32 cars spun, against 6/32 before. The solver trial
  above is now in `src/` with the lag option. Do not retune on master 4404.
- Whole laps on 4404 missed the target: 1/6 cars left the track (before: 2/6 spun). Status 2
  rose from 2.9% to 7.2% of steps. Cause of the departure: one low-certainty step
  triggered STOP, which brakes without steering in a bend. Fixed with `planning_friction` on (D48);
  published configurations still have it. Master 5505: 0/16 forced dips and 0/6 whole laps bad.
  Do not retune on master 5505.
- Background to D47: low-friction cars (about 0.72) can spin in ~10 m radius bends and never
  recover, 1 of 4 calibration car-laps with that trial. See D46.
- D49, on with the steering-lag option: solver change, 0.6 m edge margin, rear slip limit, replay on the plan's own
  clock, and terminal feedback without braking while the rear slides. The first three alone failed on master 6606 (1/56
  bend drives spun). All five passed on master 7707: 0/112 low-grip bend drives, 0/72 lap drives and 0/16 forced-dip
  drives bad; closest to the edge 0.68 m. Status 2 is 2.6% in bends and 0.8% on laps (target 0.5%). Speed is 4-6%
  lower. Do not retune on masters 6606 and 7707.
- Published configurations still replay 0.08 s stages in 0.02 s steps (BACKUP_TAIL). Fixing only that made more cars
  spin; changing it there is an owner decision, since it changes published behaviour.
- Large safety test (1,000 cars, 8 tracks, D49 `46b07f2` against D48 `f1c8eb7`, master 8808) ran on this PC and passed on
  2026-12-27: 0/1,000 bad, against 3/896. See D49. Verdict in `runs/claix-safety/verdict.txt`; raw data moved to
  the same drive, `safefilter_resutls/safefilter-safety-8808-2026-12-27` (tar files, checksums verified).
  Do not retune on master 8808 and do not run it again on CLAIX.
- Local data was moved out of `runs/` into the owner's archive folder
  `safefilter-archive-2026-12-24` (next to the repo). Its README has restore steps
  for the CLAIX evidence, policies, ensemble and Gazebo runs. Since then it is on the
  external drive STORAGE A, `safefilter_resutls/safefilter-archive-2026-12-24` (seen 2026-12-27, contents not checked).
- `results/`, `original/` and raw logs exist only on CLAIX `$WORK`, which has no
  backup, and were not checked here.
- Never push, tag, publish or set STATUS `done`.
