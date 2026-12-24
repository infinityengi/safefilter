# SafeFilter execution plan — finish the simulation release

> **For agentic workers:** this is the single, linear plan. Work the **Ledger**
> top to bottom. Use superpowers:executing-plans (one session implements) and
> request one independent review at the end of each phase. Steps use `- [ ]`.
> `docs/roadmap/RELEASE_PLAN.md` holds the *rationale*; this file holds the
> *order, commands and acceptance*. `docs/roadmap/STATUS.md` remains the only
> milestone board. If they disagree on order, this file wins; on facts, the
> newest evidence wins.

**Goal:** a release candidate where every claim is reproducible from this
repository or explicitly labelled historical/unverified, with all agent-doable
work finished and every owner-only step written as a checklist.

**Architecture:** library (`src/safefilter`), benchmarks (`benchmarks/`),
ROS 2 node (`ros2_ws/`), docs (`docs/`, Zensical via `mkdocs.yml`). Local
Docker images `safefilter:dev` and `safefilter:jazzy`/`safefilter:jazzy-sim`.

**Tech stack:** Python 3.11/3.12, uv, CasADi, acados v0.6.1 (Docker only),
ROS 2 Jazzy + Gazebo (Docker), pytest, ruff, mypy, Zensical.

**Spec:** `docs/design/spec.md`; acceptance per milestone in `docs/roadmap/M*.md`;
design precedence `docs/design/decisions.md` D3–D5.

## Global constraints

- Commit identity: `Om Prakash Sahu <op.rksahu@gmail.com>`; end every commit
  message with `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`.
  Use `git -c user.name="Om Prakash Sahu" -c user.email="op.rksahu@gmail.com" commit ...`.
- **Never push**, never publish, never tag a release, never set a STATUS state
  to `done`. Those are owner actions (Ledger section O).
- **CLAIX is run by the owner, separately.** The agent only writes the runbook
  (E2) and later ingests returned data (G1).
- Workstation `ssh workstaton_bipc393` is allowed for Docker builds and the M11
  Gazebo sweep (D5–D8). Everything else runs locally.
- Simulation only. Never write "hardware-validated", "certified", "guaranteed
  safe". Historical CLAIX numbers are labelled *historical* wherever shown.
- Preserve: `runs/` (ignored), `runs/_archive/pendrive-2026-12-19/` (read-only),
  failed runs, MCAP bags, logs. Never delete or overwrite evidence.
- Never weaken a test, gate threshold or statistic to make something pass.
- Python gates: `UV_NO_SYNC=1 make verify-host` (host) and `make verify` (Docker,
  includes acados). ROS gate: see A1. Docs gate: `uv run --no-sync zensical build --strict`
  → prints `No issues found` (verified at plan creation).

## Anti-stall operating rules (read every session)

1. Start: `git status -sb`, `git log --oneline -5`, read this Ledger. **Do not
   re-audit the repository**; the ledger and `HANDOFF.md` are the state.
2. Pick the first ledger row whose status is `todo` and whose *Deps* are `done`.
   Set it to `in-progress` (edit this file), do its steps, run its verification.
3. On success: set `done`, write the evidence (command + key output line) in the
   row's Evidence cell, commit code + this file together, continue.
4. **Blocked is not stop.** If a task needs the owner, CLAIX, missing data or a
   human: set `blocked-owner` / `blocked-data` with one sentence why, commit, and
   move to the next eligible row. Owner items are collected in section O.
5. A verification that fails after **two distinct fix attempts**: set
   `blocked-agent`, record both attempts and the exact error, commit, move on.
6. Stop the session only when (a) no eligible `todo` row remains, or (b) usage
   reaches 75 % of the session budget (`/usage`). Before stopping: commit, then
   **overwrite** `HANDOFF.md` using the template at the end of this file.
7. End of each phase (A, B, C, D, E, G): run one `code-review` agent on
   `git diff <phase-start-sha>..HEAD`; fix accepted findings in one extra commit;
   record the review result in the phase's last row. Do not stop for approval.
8. No fleets, no nested agents beyond the one phase review, no polling loops.

## Ledger

Status values: `todo`, `in-progress`, `done`, `blocked-owner`, `blocked-data`, `blocked-agent`.

| ID | Task | Deps | Where | Status | Evidence |
|---|---|---|---|---|---|
| A0 | Baseline commit of prior work + this plan | — | local | done | Baseline `e22f0e3`; plan committed next. |
| A1 | Green baseline gates | A0 | local | done | Locked `uv sync` succeeded; `UV_NO_SYNC=1 make verify-host`: 376 passed, 141 skipped; `make verify`: 493 passed, 24 skipped, 6 known warnings; `make docker-build-ros` + fresh colcon gate: 21 tests, 0 errors/failures/skips (`runs/a1-colcon.Hkfof7`); `zensical build --strict`: No issues found; `git diff --check` clean. |
| A2 | Correct architecture diagram and README details | A1 | local | done | CairoSVG render visually checked; `uv run --no-sync zensical build --strict`: No issues found. Phase A review (`9d0f184..3a837f2`): no actionable findings. |
| B1 | Verify missing-seed accounting (Release Phase 1.1) | A1 | local | done | `make test ARGS='tests/unit/test_stats.py tests/unit/test_summarize_runs.py tests/unit/test_merge_blocks.py'`: 41 passed; regression exercises both JSON and Parquet caches, the latter with no raw step log. |
| B2 | Clean-clone demo + ensemble preflight (1.2) | A1 | local | done | Clean clone at `c7b5660`, `make bench` with `final_smoke` B0/B2: 2 episodes and 16 steps each, B2 0 solver failures (`runs/b2-clean-clone-c7b5660`); ensemble preflight: 6 passed. |
| B3 | Pages workflow allows manual deploy on main (1.3, code only) | A1 | local | done | `yaml.safe_load` parsed the workflow; deploy condition permits push/manual on main only. Deployment and HTTP verification are O2. |
| B4 | Emergency STOP contract tests (Release Phase 2) | A1 | local | done | Docker `make test` on diff-drive, centreline brake and filter tightening: 44 passed including D43; ROS zero Twist and recovery history covered by A1 colcon. |
| B5 | Config NaN guards + BACKUP_TAIL spec note; phase B review | B1–B4 | local | done | `make test ARGS='tests/unit/test_smoke.py -k config_rejects'`: 19 passed; strict docs build: No issues found. Phase B review (`3a837f2..1b0cc0a`): no actionable findings. |
| C1 | Full-call deadline goes to the supervisor | B5 | local | done | Slow-tightening test reproduced NOMINAL before the fix and returned BACKUP_TAIL/DEADLINE_EXCEEDED after; `make verify`: 498 passed, 24 skipped, 6 known warnings (`runs/c1-verify.log`); strict docs build: No issues found. |
| C2 | Hard-infeasibility metric (status 4 or 9) | B5 | local | done | Docker `make test` on stats, summary, merge and figures: 47 passed. Raw and summarized logs both report 2/5 hard-infeasible, one other nonzero status, and missing seed 43 separately. |
| C3 | Lap suite config with realistic step budget | B5 | local | done | Docker `make test` on lap measurement and merge blocks: 14 passed; Hydra resolves two laps at 20 ms with 56,300/59,700 steps. |
| C4 | Failure-replay tool (`benchmarks/replay_episode.py`) | B5 | local | done | Docker `test_final_smoke.py`, `test_lap_measurement.py`, `test_safe_gym.py`: 24 passed; renamed episode-1 manifest replays byte-identical main Parquet with trace rows 2–4. Historical failure manifests remain G1. |
| C5 | M6 statistical-target decision memo; phase C review | C1–C4 | local | done | Strict docs build: No issues found. D45 proposed; O6 remains owner-only. Phase C review (`0bfa805..7930b53`): one finding adjudicated below, no accepted code changes. |
| D1 | Post-filter actuator-delay routing | B5 | local | done | Old graph failed the filtered-delay case; fresh Jazzy colcon gate: 25 tests, 0 errors/failures/skips (`runs/d1-colcon.dllyr4`). |
| D2 | Deterministic 30-scenario generator | D1 | local | done | Determinism and distances: `test_scenarios.py` passed; all 60 endpoints lie in free cells with five-cell padding in the installed `nav2_bringup/maps/tb3_sandbox.pgm`. |
| D3 | Clearance/collision metric from odometry + geometry | D2 | local | done | `pytest -q tests/unit/test_m11_clearance.py`: 2 passed. Waffle disc radius 0.24 m bounds the offset chassis in `/opt/ros/jazzy/share/nav2_minimal_tb3_sim/urdf/gz_waffle.sdf.xacro`. |
| D4 | Sweep runner + summary table | D3 | local | done | `UV_NO_SYNC=1 make verify-host`: 395 passed, 143 skipped; ROS `colcon test --packages-select safefilter_ros`: 27 passed; focused M11 tests: 11 passed. |
| D5 | Workstation setup | D4 | workstation | done | Ruling: the workstation's Docker build network is blocked, so the local PC replaces it. It already has `safefilter:jazzy-sim` (`74fb52246c5c`), and ROS is rebuilt from HEAD into `runs/<sweep>/colcon` for each sweep. Cost if wrong: results come from a different host than planned; every manifest records the source SHA. Earlier workstation failure: apt could not resolve `packages.ros.org` behind the proxy. |
| D6 | Pilot: 1 scenario × 4 modes | D5 | local | done | `runs/m11-pilot-2026-12-19` @ `02d53a9`: three of four trials reached the goal; filtered 50.0 Hz, tick p99 3.8 ms; filtered-delay 50.0 Hz, p99 0.86 ms; delay samples p50 about 61 ms with some outside 40–80 ms; clearance computed for all four. filtered-delay attempt 1 hung in Nav2 bringup (`Configuring waypoint_follower`, "Timed out waiting for the navigator to activate") before sending a goal; the identical retry (`retry1`) completed. Ruling: the sweep retries only pre-goal Nav2 bringup timeouts, up to three attempts, and keeps every attempt; summaries keep them in the denominator. Cost if wrong: hides a mode-dependent startup fault, so bringup failures are reported per mode. |
| D7 | Full M11 sweep: 30 × 4 | D6 | local | done | `runs/m11-sweep-2026-12-19` (first pass `aa4cc32`, resume `d57b063`, two passes): 120/120 pairs reached goal, 137 attempts; all 17 failed attempts pre-goal and retained. Gate: filtered 0 D3 collisions met; p99 3.19/3.59 ms met; `filtered` 49.97 Hz missed (< 50); unfiltered 0 collisions (min clearance 0.032 m) so no contrast; delay max 83.6 ms. Ruling (prior row): MCAP-subscription wait added to bringup errors. |
| D8 | Demo 2 media + M11 docs; phase D review | D7 | local | done | `make_ros_media.py` scenario 0 filtered bag → `docs/assets/gazebo_replay.gif` (50 frames, visually checked); `docs/results.md` §8 + STATUS M11 notes (state unchanged); strict docs build: No issues found. Phase D review (`5674293..4fb9d21`): two findings accepted — docs count corrected to 17 failed attempts (12 MCAP); sweep now treats an attempt whose launcher ended without a terminal manifest as final (possible post-goal kill). `test_m11_sweep.py`: 10 passed; real sweep 120/120 pairs complete; `make verify-host`: 400 passed, 143 skipped; strict docs build: No issues found. |
| E1 | Packaging + notebook receipts | C5 | local | done | `uv build`: sdist/wheel 0.1.0; fresh `/tmp/wh` import printed `0.1.0`; `uv run --no-sync --extra viz pytest -q tests/unit/test_notebooks.py`: 1 passed. |
| E2 | CLAIX runbook for the owner | C5 | local | done | `slurm/RUNBOOK.md`; `uv run --no-sync --extra bench python -m slurm.sweep count`: M8 368 episodes = 23 tasks; paired M7 = 6 tasks/threshold; lap suite = 65 tasks per suite. `git diff --check` clean. Pendrive package at `E:\\safefilter-claix-2026-12-19` independently passed all 50 `SHA256SUMS` entries. Ruling: `HANDOFF/slurm/README.md` is absent; used `slurm/README.md`'s historical recovery section instead. Cost if wrong: could omit an owner-only transfer detail, so the runbook requires verified source paths and stops on missing provenance. |
| E3 | ≤ 6-page technical report (`paper/`) | D8 | local | done | IEEEtran `latexmk -pdf`; `pdfinfo`: 3 pages; rendered and checked the result tables and figures. Historical source and local evidence are separated. |
| E4 | 9 slides (`slides/`) | E3 | local | done | Beamer `latexmk -pdf`; `pdfinfo`: 9 pages; build log has no overfull boxes. Deck links the historical replay rather than embedding animation in the PDF. |
| E5 | ≤ 90 s video | D8 | local | done | `bash scripts/make_video.sh`; `ffprobe`: 19.000 s, H.264, 960×540; decoded without errors and checked both evidence captions. |
| E6 | Consistency pass + release-candidate checklist; phase E review | E1–E5 | local | done | Host: 400 passed, 143 skipped; Docker: 519 passed, 24 skipped, 6 known warnings (`runs/e6-verify-{host,docker}.log`); Jazzy colcon: 27 tests, 0 errors/failures/skips (`runs/e6-colcon.l9vELU`); strict Zensical: No issues found. Phase E review (`fa20065..04f8b16`): all five findings addressed (source revision, D3 denominator, injector timing, exact smoke command and non-overwriting reel rebuild). Revised PDFs: 3/9 pages, no overfull boxes; two-arm smoke: 2 episodes and 16 steps each, B2 0 solver failures; rerendered reel byte-identical. |
| G1 | Ingest owner-returned CLAIX data; phase G review | O1 | local | done | Outer SHA-256 OK; 14,373/14,373 files OK. `benchmarks/claix_evidence.py` → `runs/g1-2026-12-24/`; results in `docs/results.md` §9. M7, M8 and most M12 targets missed (`M_full_quad` 5/100 Spielberg, 91/100 Hockenheim). PDFs 3/9 pages. Phase G review (from `77269bb`): two findings, both fixed (historical scope box; digest wording). `make verify-host`: 424 passed, 144 skipped; strict docs build: No issues found. Docker gate not rerun: no `src/` change. |

## Review focus (failure modes no single task test covers)

1. A run that is missing, timed out or crashed must never count as a success or
   as "no violation" anywhere (stats, figures, M11 summary, report).
2. Historical numbers must never be presented as produced by current HEAD.
3. A Gazebo trial with no contact message is not "no collision"; only the D3
   clearance metric plus contact data decides.
4. Delayed modes must delay the **filtered** command (after D1), and the
   measured delay distribution must be reported, including exceedances.
5. STOP must output the emergency action (zero Twist / straight braking),
   never terminal steering, including while waiting for recovery.

---

## Phase A — stabilize

### A1: Green baseline gates
- [x] `uv sync --locked --extra dev --extra bench --extra docs --extra viz`
- [x] `UV_NO_SYNC=1 make verify-host` → expect exit 0 (last known: 376 passed, 141 skipped).
- [x] `make docker-build` if `docker image inspect safefilter:dev` fails; then `make verify`
      → exit 0 (last known: 493 passed, 24 skipped; 6 acados `W_e` warnings are known).
- [x] ROS gate: `make docker-build-ros` if needed. Use a fresh output directory so
      `colcon test-result` does not count saved reports from earlier runs:
      ```bash
      docker run --rm -v "$PWD":/ws/safefilter safefilter:jazzy bash -lc '
        mkdir -p runs && gate=$(mktemp -d "$PWD/runs/a1-colcon.XXXXXX") && cd ros2_ws &&
        colcon --log-base "$gate/log" build --build-base "$gate/build" --install-base "$gate/install" --symlink-install &&
        colcon --log-base "$gate/log" test --build-base "$gate/build" --install-base "$gate/install" &&
        colcon test-result --test-result-base "$gate/build" --verbose
      '
      ```
      Expect 0 errors/failures.
- [x] Docs gate passes; `git diff --check` clean.
- [x] Any failure: use superpowers:systematic-debugging, fix, re-run. Record counts in Evidence. Commit.

Ruling: declare and install `nav2_msgs` in base Jazzy rather than skip trial-runner
tests, and isolate colcon output rather than delete old reports. The added ROS
dependency is limited to the message package; the full Nav2 stack remains sim-only.

### A2: Correct architecture diagram and README details
**Files:** `docs/design/spec.md` §3 (ASCII diagram + text), `docs/assets/architecture.svg`,
`README.md` "Architecture" section, `docs/index.md` if it repeats the claims.
Verified mismatches to fix (code is the truth; do not change code here):
- [x] Stage 6 "Logger" is drawn inside `SafetyFilter.filter`; `filter.py` does no logging.
      `StepRecord` is written by the caller (`benchmarks/run_mc.py` via `src/safefilter/logging.py`).
      Move the logger outside the filter box, labelled "caller (benchmarks) logs StepRecord → Parquet".
- [x] The ROS 2 node builds `SafetyFilter(model, backend, DiffDriveBrake(model), config=config)`
      (`safefilter_node.py:69`) with **no** tightening modules. Label the ROS 2 output path
      "ROS 2 node: nominal PSF (no ensemble/latency/estimator tightening)".
- [x] Stage 0: input failure goes to `BackupSupervisor.update(estimate_stale=…, nan_detected=…)`
      which yields STOP; recovery needs `recover_after_k_solves` good solves. Say so.
- [x] Deadline: the supervisor receives `solve_time_s` (solve only). Until C1 lands, README
      "deadline miss" must say "solver deadline miss". (C1 updates this text again.)
- [x] STOP output: draw/describe STOP as `backup.emergency_stop(x)` (zero Twist / straight
      braking), distinct from TERMINAL `backup(x)`.
- [x] README feature list: replace "split-conformal calibration (0.952 joint Bonferroni
      coverage)" with "split-conformal calibration (historical joint coverage 0.952; the M6
      per-dimension gate was missed and wet-surface certainty rose — see results)".
      Verify the "5-member" count against `configs/` ensemble settings; fix if different.
- [x] Render check: `uv run --with cairosvg python -c "import cairosvg; cairosvg.svg2png(url='docs/assets/architecture.svg', write_to='/tmp/arch.png')"`
      then view `/tmp/arch.png`. Docs gate passes. Commit "docs: correct architecture diagram".

## Phase B — verify work already in the tree, then tick it

Release-plan items 1.1, 1.2 and Phase 2 were implemented in the dirty tree before
this plan. Each B task **verifies with the stated tests, adds only missing tests,
and ticks the matching checkbox in `RELEASE_PLAN.md`**.

### B1: Missing-seed accounting
- [x] `make test ARGS='tests/unit/test_stats.py tests/unit/test_summarize_runs.py tests/unit/test_merge_blocks.py'` → all pass, none skipped.
- [x] Confirm a test asserts, before **and** after `_run(tmp_path)`: `missing_seeds == failed_seeds == [43]`,
      `adverse_episodes == 1`, for (a) seed absent from every variant, (b) manifest-only variant,
      (c) cached `episodes.parquet`. Add any missing case to `tests/unit/test_stats.py`. Tick 1.1.

### B2: Clean-clone demo + preflight
- [x] `clone=$(mktemp -d /tmp/sf-clean.XXXXXX) && git clone -q . "$clone" && make -C "$clone" bench ARGS='benchmarks/run_mc.py experiment=final_smoke experiment.variants=[B0_no_filter,B2_nominal_psf]'`
      → each `runs/final_smoke/<variant>/smoke_summary.json` reports 2 episodes, 16 steps; B2 0 solver failures.
- [x] Tests exist for `_preflight_ensembles` (`benchmarks/run_mc.py:419`): missing file, wrong digest,
      valid file. Add missing ones. Tick 1.2. Preserve run evidence and remove the temporary clone.

### B3: Pages workflow
- [x] `.github/workflows/docs.yml:31` → `if: (github.event_name == 'push' || github.event_name == 'workflow_dispatch') && github.ref == 'refs/heads/main'`.
      PRs stay build-only. Validate: `uv run --with pyyaml python -c "import yaml;yaml.safe_load(open('.github/workflows/docs.yml'))"`.
- [x] Deploy + HTTP 200 check is owner item O2. Set B3 `done` for the code part.

### B4: Emergency STOP contract
- [x] Confirm command-value (not only mode) assertions exist; add missing ones:
      `tests/unit/test_diffdrive_casadi.py`: STOP returns `[0.0, 0.0]` on every STOP tick for stale
      estimate, NaN input, low certainty, solver status 1; recovery to NOMINAL only after 3 good solves;
      TERMINAL still returns `backup(x)` feedback. Use the reproducer in RELEASE_PLAN Phase 2
      (lags 0.2/0.35 s, horizon 20, `dt_fine=.05`, `deadline_s=1`, `max_estimate_age_s=.1`,
      state `[0,0,0,.2,.1]`, proposal `[.2,.1]`, ages `[0,1,0,0,0]`) — STOP ticks must not equal `[-0.26, -0.65119]`.
      `tests/unit/test_centreline_brake.py`: racing STOP at `n=1`, `vx=4`, zero curvature has steering `0.0`
      and braking force ≤ 0; never reverses (vx stays ≥ 0 over a 2 s rollout).
- [x] `ros2_ws/.../test_watchdogs_launch.py` or `test_safefilter_node.py`: a STOP result publishes zero Twist.
- [x] D43 regression (60 ms delayed braking) stays green. Tick Phase 2 checkbox 1–2.

### B5: Config guards, BACKUP_TAIL note, phase review
- [x] `tests/unit/test_smoke.py::test_config_rejects_nonfinite_timing_and_tolerance` covers NaN for `dt_fine`, `dt_coarse`,
      `deadline_s`, `passthrough_tol` (code at `src/safefilter/config.py:56-62` already rejects). Tick.
- [x] Add to spec §8 one paragraph: "BACKUP_TAIL replays stored inputs; no feedback term is implemented."
- [x] Phase B review (rule 7). Commit.

## Phase C — remaining library/benchmark fixes (local)

### C1: Full-call deadline
**Files:** `src/safefilter/filter.py` (~L285–340), `tests/unit/test_filter_tightening.py`.
- [x] Failing test `test_slow_preprocessing_triggers_deadline`: a tightening module whose
      `margins` call sleeps `1.5 × deadline_s` with a fast solver → `result.mode is not FilterMode.NOMINAL`
      and the reason names the deadline.
- [x] Implement: pass `monotonic() - start` (elapsed since the filter tick begins, measured
      immediately before `self._supervisor.update`) as the supervisor's time input; keep the
      solve-only time in the result/StepRecord `solve_time_s`. Offline configs (deadline 120 s) unaffected.
- [x] `make verify` green; update README/spec deadline wording ("full filter-call deadline"). Commit.

Ruling: use the existing monotonic clock so the duration has the same start
as `total_time_s`; preserve STOP on a nonfinite solver time separately.

### C2: Hard-infeasibility metric
**Files:** `benchmarks/summarize_runs.py`, `benchmarks/stats.py`, tests in `tests/unit/test_summarize_runs.py`.
- [x] Definition (record as decision D44 in `docs/design/decisions.md`): a step is
      *hard-infeasible* iff `solver_status in {4, 9}` (acados QP failure / infeasible, spec line 304).
      Other nonzero statuses are reported separately as `other_nonzero_status_steps`.
- [x] Test: fixture with statuses `[0,0,4,2,9]` → `hard_infeasible_steps == 2`, rate `2/5`,
      `other_nonzero_status_steps == 1`; missing episodes are excluded from the step denominator
      and reported as missing. Implement; carry into `summary.json` and `compare()` output. Commit.

### C3: Lap suite
- [x] Create `configs/experiment/lap_suite.yaml` (inherit `final`), `laps: 2`, step 20 ms,
      `max_steps: 56300` for Spielberg (2 × 4315.91 m / 9.2 m/s = 46,913 steps × 1.2) and
      `59700` for Hockenheim (2 × 4569.83 m → 49,673 × 1.2). Header comment: predeclared timeout;
      nonfinishers counted; this suite is run on CLAIX by the owner (E2).
- [x] Test (`tests/integration/test_lap_measurement.py`): config resolves, budgets as above. Commit.

### C4: Failure-replay tool
- [x] `benchmarks/replay_episode.py --manifest <episode.manifest.json> --out <dir> [--steps a:b]`
      re-runs one episode from its **manifest seed and resolved config** (not the episode number)
      and writes Parquet with the extra fields listed in RELEASE_PLAN Phase 3 bullet 2 where available.
- [x] Test on a `final_smoke` episode: replay reproduces the original step Parquet hash (or identical
      `x`, `u_safe` arrays). Real failure replays (M8 0166, Spielberg 0022, shock) need CLAIX data → G1.

### C5: M6 decision memo + phase review
- [x] Write `docs/design/decisions.md` entry "D45 (proposed, owner decides)": marginal 93.5–96.5 %
      per dimension (missed: 99.08/97.57/97.69 %) vs joint Bonferroni (met: 95.2 %). Options + consequence.
      Add owner item O6. Do not retune.
- [x] Phase C review. Commit.

Ruling: the review's suspected NaN deadline regression in the replay logger
does not affect control. `SafetyFilter` checks nonfinite solver time before
selecting the command, as proven by C1's STOP test. Replay trace collection
runs after that decision and does not need a second supervisor.

## Phase D — M11 Gazebo evidence (workstation)

### D1: Post-filter actuator-delay routing
**Files:** `ros2_ws/src/safefilter_ros/launch/safefilter.launch.py:35-70`, launch tests.
- [x] Target graph — filtered-delay: smoother → `/cmd_vel_presafe` → filter → `/cmd_vel_safe_predelay`
      → `delay_injector` → `/cmd_vel_smoothed`. unfiltered-delay: `/cmd_vel_presafe` → injector →
      `/cmd_vel_smoothed`. Non-delay modes unchanged.
- [x] Failing launch-description test asserting these remappings for all four modes; implement; colcon gate green.
- [x] Update M11 card "Pitfalls" text (the "injector delays the proposal before the filter" sentence). Commit.

### D2: Scenario generator
- [x] `ros2_ws/src/safefilter_ros/safefilter_ros/scenarios.py`: `make_scenarios(n: int = 30, seed: int = 2026) -> list[Scenario]`,
      `Scenario(id, spawn: tuple[float,float], goal: tuple[float,float], obstacles: list[tuple[float,float,float]])` (x, y, radius),
      inside the TB3 world bounds used by the pilots; spawn/goal ≥ 0.5 m from every obstacle edge;
      spawn–goal distance ≥ 2 m; deterministic.
- [x] Tests: determinism (same seed → identical JSON), constraints above, 30 distinct scenarios.
      Write `configs/m11_scenarios.json`. Commit.

### D3: Clearance metric
- [x] `benchmarks/m11_clearance.py`: `min_clearance(odom_xy: np.ndarray, obstacles, robot_radius_m: float) -> float`
      (signed distance robot disc ↔ nearest obstacle disc). Use the TB3 radius from the installed model
      (record source path); collision iff clearance ≤ 0. Contact topics are secondary evidence.
- [x] Tests: synthetic straight pass at 0.3 m → 0.3 − r; overlap → negative; empty odometry → error, not "safe". Commit.

### D4: Sweep runner + summary
- [ ] `scripts/m11_sweep.py --scenarios configs/m11_scenarios.json --modes unfiltered filtered unfiltered-delay filtered-delay --runs-dir runs/m11-sweep-<date> [--only 0]`
      calling `trial_runner` per (scenario, mode) with `record_contacts:=true`; resumable (skips completed
      manifests); never deletes failures.
- [ ] `benchmarks/m11_summary.py runs/m11-sweep-<date>` → CSV + Markdown: per mode collisions (D3),
      min clearance, goal reached, timeouts/crashes (counted, never as success), node rate, tick p99,
      delay distribution incl. count outside 40–80 ms. Unit-test on two fake trial dirs. Commit.

### D5: Workstation setup
- [ ] Local: `git bundle create /tmp/sf.bundle --all`; `scp /tmp/sf.bundle workstaton_bipc393:~/`;
      remote: `git clone ~/sf.bundle ~/workspace/safefilter`. Build `safefilter:jazzy-sim` there
      (`make docker-build-ros` and the sim image per `docker/docker-compose.yml`). Evidence: image IDs, HEAD SHA.

### D6: Pilot
- [ ] Remote: `scripts/m11_sweep.py ... --only 0`. Pass criteria: 4 trials have manifests with clean
      source SHA; filtered modes ≥ 50 Hz and tick p99 < 12 ms; delayed modes show filtered-command delay;
      clearance computed for all 4. Fail → fix locally, re-bundle, repeat (max two attempts, then `blocked-agent`).

### D7: Full sweep
- [ ] Remote: full 30 × 4; then `m11_summary.py`. Copy summary CSV/MD + bags index back to local
      `runs/m11-sweep-<date>/` (ignored). Gate (M11 card): filtered 0 collisions, unfiltered shows
      collisions/grazes, ≥ 50 Hz, p99 < 12 ms. **Record met/missed honestly; never rerun to hide failures.**

### D8: Demo 2 media + docs + phase review
- [ ] `python benchmarks/make_ros_media.py <bag> docs/assets/gazebo_replay.gif` for one paired scenario.
- [ ] Add M11 section to `docs/results.md` (simulation, date, SHA, table from D7); STATUS M11 Notes:
      gate met/missed/unverified (state stays `awaiting-compute`). Phase D review. Commit.

## Phase E — release materials

### E1: Packaging + notebook
- [ ] `uv build`; fresh venv `uv venv /tmp/wh && uv pip install --python /tmp/wh dist/*.whl && /tmp/wh/bin/python -c "import safefilter;print(safefilter.__version__)"` → `0.1.0`.
- [ ] `uv run --no-sync --extra viz pytest -q tests/unit/test_notebooks.py` passes. Update M10 Notes. Colab = O3.

### E2: CLAIX runbook (owner executes)
- [ ] Create `slurm/RUNBOOK.md`: (1) transfer/verify archives from original PC (from HANDOFF/
      `slurm/README.md` recovery section, with `sha256sum -c`), (2) `slurm/build_sif.sh` and SIF checksum,
      (3) exact `sbatch` lines for: failure replays (C4 tool) M8 0166, Spielberg 0022, shock
      0002/0005/0009/0018/0025/0028; M8 ≥ 368 zero-event episodes per chosen variant (predeclared);
      M7 B2 vs L2L3 at certainty thresholds 0.35/0.5/0.7/0.9 on development seeds then held-out;
      lap suite (C3); (4) what to copy back (manifests, Parquet, logs, `sha256sum` list) into
      `runs/_archive/claix-<date>/`. Commit.

### E3: Report
- [x] `paper/main.tex` (IEEEtran, ≤ 6 pages) using spec §16 structure and existing figures in
      `docs/assets/`. Every number cites its source table; historical numbers labelled historical.
      Build from the repository root with `rsvg-convert`, `latexmk`, IEEEtran,
      Beamer, and `pdfinfo` installed. On Ubuntu, the packages are `librsvg2-bin`,
      `latexmk`, `texlive-publishers`, `texlive-latex-recommended`,
      `texlive-fonts-recommended`, `texlive-pictures`, and `poppler-utils`.
      ```bash
      mkdir -p runs/release-figures/{paper,slides}
      for figure in architecture fig1_track fig5_timing ensemble_reliability first_violations; do
          rsvg-convert -f pdf "docs/assets/$figure.svg" -o "runs/release-figures/$figure.pdf" || exit
      done
      for doc in paper slides; do
          (cd "$doc" && latexmk -pdf -halt-on-error -outdir="../runs/release-figures/$doc" main.tex) || exit
          pdfinfo "runs/release-figures/$doc/main.pdf" | grep '^Pages:'
      done
      ```
      Check the report page count is ≤ 6. The minimal local container avoids
      downloading the full TeX Live image. Reviewed PDFs for the site are
      copied to `docs/assets/report.pdf` and `docs/assets/slides.pdf`.

### E4: Slides
- [x] `slides/main.tex` (Beamer, 9 frames) following the report; same build; `pdfinfo` → 9 pages.

### E5: Video
- [x] `scripts/make_video.sh`: ffmpeg concat of title card, `smoke_replay.gif`, `hero_spielberg.gif`
      (labelled historical), `gazebo_replay.gif` → `docs/assets/demo.mp4`.
- [x] `ffprobe -v error -show_entries format=duration docs/assets/demo.mp4` ≤ 90 s.
      To rerender without overwriting the checked-in reel, pass a fresh
      output path: `bash scripts/make_video.sh runs/demo-candidate.mp4`.
      Review and check the candidate before copying it to `docs/assets/demo.mp4`.

### E6: Consistency pass + RC checklist + phase review
- [x] Grep README/docs/paper/slides for "guarantee|certif|hardware|validated" and fix any overclaim.
- [x] STATUS.md Notes updated per card (met/missed/unverified); no state set to `done`.
- [x] `CHANGELOG.md` "Unreleased" lists changes. Full gates (A1) green. Phase E review. Commit.
- [x] Overwrite `HANDOFF.md` with the release candidate state and open owner items.

**Release-candidate checklist:** Build the PDFs from `paper/main.tex` and
`slides/main.tex` using the committed SVG assets, rerender the demo reel if
its input assets change, and check the page/duration limits. Confirm that the
host, Docker/acados, Jazzy colcon and strict docs gates pass. Keep the local
smoke and Gazebo evidence separate from the historical racing tables, retain
all failed attempts, and call out missed or unverified milestone criteria in
STATUS. This is a simulation research preview: O1–O7 below remain owner
actions, not prerequisites to describing the verified local artifacts as a
candidate. No push, tag, publication or milestone sign-off is implied.

## Phase G — after the owner returns CLAIX data

### G1: Ingest
- [x] Verify checksums of `runs/_archive/claix-<date>/`; reconcile manifests (source SHA, seeds, track
      hashes, overrides, policy/weights digests) per RELEASE_PLAN Phase 0. Rebuild tables with
      `benchmarks/summarize_runs.py` + `stats.compare`; regenerate figures; update `docs/results.md`,
      report and slides. Phase G review. Commit.

## Section O — owner-only items (agent never does these)

| ID | Item | Unblocks |
|---|---|---|
| O1 | **Done 2026-12-24.** Run `slurm/RUNBOOK.md` on CLAIX; copy results to `runs/_archive/claix-<date>/` | G1 |
| O2 | Approve push; run docs workflow on main; check site root + results page return HTTP 200 | M10 |
| O3 | Colab "Run All" on the notebook; record link | M10 |
| O4 | Qualified controls review of STOP/TERMINAL/BACKUP_TAIL behaviour | M7/M11 claims |
| O5 | Milestone sign-off (`done`) and any version tag | release |
| O6 | Decide [D45](../design/decisions.md#d45-proposed-owner-decides-m6-coverage-target) (M6 coverage target) | M6 |
| O7 | Approve final report/slides/video for publication | M12 |

## HANDOFF.md template (overwrite, ≤ 60 lines)

```markdown
# SafeFilter handoff
Updated: <date time> | HEAD: <sha> | Tree: clean/dirty
Plan: docs/roadmap/EXECUTION_PLAN.md (ledger is the state)
## Last session
- Done: <ledger IDs>
- Blocked: <ID — reason>
## Next
- First eligible row: <ID> — <task>
## Gates at HEAD
- verify-host: <passed/skipped> | verify: <...> | colcon: <...> | docs: ok/fail
## Notes the next session must know (max 5 bullets)
```
