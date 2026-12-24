# SafeFilter: v0.1.0 to a defensible simulation release

> **Execution order, commands and progress live in [EXECUTION_PLAN.md](EXECUTION_PLAN.md).**
> This document keeps the rationale and evidence behind each item. The
> "First patch … Stop" and "separate assignment" wording below is historical;
> follow the execution plan's anti-stall rules instead.

## Primary goal

A new user can run a demo from a clean clone, tell exactly what happens on a bad measurement, and reproduce the evidence for each safety and performance claim. Keep v0.1.0 as a research preview until the release gates are met or explicitly revised by the owner.

**Scope:** assessment and proposed work, 2026-12-19. `infinityengi/safefilter` main `751bab5`, tag `v0.1.0` at `236516c`. Paths below are relative to the repository root unless indicated. [STATUS.md](STATUS.md) remains the milestone record. This plan does not change the release, policies, or milestone states. It is not hardware validation or a certification.

**Approach:** repair evidence handling and the emergency contract first, then use small replays to decide whether longer runs are worthwhile. A presentation-only pass leaves real defects; a full repeat of the 3,940 evaluations before fixing measurement would repeat the same ambiguities. The core public API and Python 3.11/3.12, CasADi, Docker/acados and ROS 2 Jazzy stack can stay.

**Start with Phase 1, item 1.** The Phase 0 audit below is enough to start local fixes. Recovering historical manifests blocks new benchmark claims, not the missing-seed regression. Treat each item as a separate assignment. Require independent review before accepting each patch; return to the owner before spending on new experiments.

## Phase 0 — Reconcile evidence before spending

**How this serves the primary goal:** readers know which results belong to which implementation and which goals are still open.

[Decisions D3–D5](../design/decisions.md) settle the source conflict. Use the **Predictive Safety Filter Build Plan** (pp. 50–55, 60–64, 74–75) for design numbers and the [P4 research and build guide](../research/guide.md) (milestone table, §§8, 14) for acceptance. The shorter **Uncertainty-Aware Predictive Safety Filter Library Research and Build Report** (pp. 12–13) offers alternatives, not a new contract. Do not mix its ~10k episodes and Wilson intervals with the adopted exact-binomial protocol. Retain the shared goal: minimally modify a planner's action, measure all three uncertainty sources, and keep empirical findings distinct from nominal-model guarantees.

GitHub returned no milestone objects or open issues. `docs/roadmap/STATUS.md:7-25` is authoritative: six `agent-done`, seven `awaiting-compute`, none `done`. These are workflow labels, not a score. Only the owner signs off. Record each gate as **met / missed / unverified** in Notes without replacing the workflow states.

*Rows M7, M8 and M12 predate the verified runs in [results §9](../results.md#9-verified-claix-evaluation-2026-12-19); STATUS has the current outcomes.*

| Cards | Evidence and next decision |
|---|---|
| M0–M4 | M0's note predates successful [host CI](https://github.com/infinityengi/safefilter/actions/runs/50380925049) and [Docker](https://github.com/infinityengi/safefilter/actions/runs/50380925026) at HEAD. Attach the receipts. M1–4 explicitly end at `agent-done`; preserve their fixtures, including the 0/200 filtered pendulum result. |
| M5 | Three 500k-step SAC policies and 50/50 unfiltered violations per seed are recorded. Check progress versus overspeed Pure Pursuit, corner-entry clustering and absence of reversing/spinning exploits before accepting the driver (`M05-rl-driver.md:25-33`). Reuse the frozen checkpoint. |
| M6 | Joint coverage 95.2% does not settle the written **per-dimension** 93.5–96.5% gate. Observed 99.08%, 97.57%, 97.69%; nominal Bonferroni marginal is 98.33%. Wet certainty **rose** 0.995514 → 0.999524 instead of falling >40%. AUROC 0.5728/0.2141/0.0751. Resolve the statistical target explicitly before retuning (`docs/results.md:35-42`, `benchmarks/eval_ensemble.py:12-24,161-201`). |
| M7 | Shock: quadrature 6/30, nominal 5/30, Minkowski 2/30. Full vs nominal adjusted p=1; fewer observed failures for Minkowski do not establish superiority. The specific paired L2L3 vs B2 comparison and four-threshold sweep are not established by `final` (no L2L3) or `m8_evidence` (no B2). See `M07-uncertainty-tightening.md:27-34`, `docs/results.md:139-172`. |
| M8 | All seven variants 1/300, not 0 in ≥299. Covariance stress was reported. Full-call median/p99 20.66/33.22 ms on CLAIX; solve median/p99 9.43/21.87 ms. Neither is workstation evidence for full-step median <6 ms. `docs/results.md:46-67,174-187`. |
| M9 | M12 ran the baseline set. Audit B1 and B3 failure rates, input limits and shared conditions before attributing differences solely to tightening. B4 is privileged, not a deployable comparator. |
| M10 | Packaging note refers to 0.0.1, source is 0.1.0. Public Pages returned 404. Fresh wheel and real Colab run still need receipts. |
| M11 | Four ROS tests and watchdog latencies recorded; 30 scenarios × 4 modes outstanding. Watchdog latency **after timeout** differs from time since last receipt (`M11-ros2-node.md:23-34`). |
| M12 | Core 13 × (50+50+30) + 3 × 50 covariance + 7 × 300 robustness = 3,940 evaluations, not independent seeds. Spielberg 1/50 equals 2%, not strictly <2%; Hockenheim 0/50 still has a 7.11% two-sided upper limit. Lap loss, hard infeasibility and individual tightening benefits remain unestablished. Demo 2, paper, slides, video and release evidence outstanding. |

- [x] *(2026-12-24: identified as historical; 17 episodes recovered, of which `final` records `e7905753` and `m8_evidence` `71e2110f`. Neither commit is in this repository. New runs in `docs/results.md` §9 match the public lockfile.)* Reconcile `docs/results.md:8-23` with `RunManifest.capture` (`src/safefilter/logging.py:85-110`), `slurm/README.md` and D41–43. The reported `e790575…` did not resolve locally or on public GitHub (422); recorded lock hash `21c9e09a…` matches the separate local `p4/uv.lock`, not public HEAD `1ac39265…`. Recover an immutable source snapshot or identify the runs as historical. Never relabel historical data as HEAD.
- [x] *(2026-12-24: done for the new suites in §9; unknown for the historical suites beyond the 17 recovered episodes.)* For each suite verify resolved policy, hashes, overrides, block size, seed map, track, delay, friction, and pre/post-D43 revision. `m8_evidence` resolves to Pure Pursuit, `final` to SAC. `configs/experiment/final.yaml:29-34`, `benchmarks/run_mc.py:301-329` and `src/safefilter/sim/racing_env.py:65-75` yield wet friction `dry × 0.526315789…` (roughly 0.342–0.605), not constant 0.4. These are current defaults, **not proof** of archived overrides. Check manifests before changing claims. Record unknowns; keep historical tables intact.

## Phase 1 — Fix missing-seed accounting and the first-run experience

**How this serves the primary goal:** users get an executable example, and missing runs cannot improve the reported outcome.

1. **First patch: missing seeds.** `benchmarks/stats.py:143-202,229-284` prefers `episodes.parquet` then `summary.json` over raw logs. Only the raw reader restores expected seeds. `benchmarks/summarize_runs.py:166-198` emits observed episodes. With planned `[42,43]` and only successful 42, the actual CLI changed `compare()` from `missing: [43] failed: [43] adverse: 1` to `missing: [] failed: [] adverse: 0`. This demonstrates a reporting defect, not that a published run lost a seed.
   - [x] In `tests/unit/test_stats.py` use `_write_episode` and `_run` from `tests/unit/test_summarize_runs.py:14-41`. Assert one observed episode, zero observed violations, `missing_seeds == failed_seeds == [43]`, `adverse_episodes == 1` and identical adverse confidence bounds before and after summarizing. Cover a seed absent from **every** variant, a manifest-only variant and cached directory `episodes.parquet`; preserve clean standalone tables.
   - [x] Run `make test ARGS='tests/unit/test_stats.py tests/unit/test_summarize_runs.py tests/unit/test_merge_blocks.py'` red, then green. In directory-based `compare(run_dir, reference="B2_nominal_psf")` reconcile all available variant seed manifests regardless of cached format, retaining null observations and rejecting duplicates. Keep observed violations separate from adverse outcomes. Do not infer missing seeds for a standalone DataFrame without a plan.
2. **First demo.** A clean Git clone in `safefilter:dev` failed `experiment=final_smoke` on absent `runs/ensemble/residual/weights.npz`. `tests/integration/test_final_smoke.py:13-43` creates temporary synthetic weights; passing this test does not supply users with trained weights.
   - [x] Give `README.md` and `docs/GETTING_STARTED.md` an artifact-free first run. This command's Python entry point worked in a clean clone with the synthetic circle: `make bench ARGS='benchmarks/run_mc.py experiment=final_smoke experiment.variants=[B0_no_filter,B2_nominal_psf]'`. Expect two episodes and 16 steps per variant, zero B2 failures. This checks wiring, not safety.
   - [x] Add explicit artifact preflight before starting a weighted suite in `benchmarks/run_mc.py:454-517`. Explain how to obtain or build and verify real weights; never silently substitute fixtures in evidence runs. Check missing, wrong-digest and valid artifacts; re-run the documented examples from a clean clone.
3. **Pages.** [Push deploy](https://github.com/infinityengi/safefilter/actions/runs/50380924943) failed 404; [manual build](https://github.com/infinityengi/safefilter/actions/runs/50381626768) skipped deploy because `.github/workflows/docs.yml:31` permits pushes only. Pages now reports `build_type=workflow`.
   - [x] Allow `workflow_dispatch` **only on main** alongside pushes. PRs and other refs stay build-only.
   - [ ] Owner item O2: verify successful deploy and HTTP 200 with expected content at the site root and results page. Do not publish from an offline agent.

## Phase 2 — Separate emergency STOP from terminal control

**How this serves the primary goal:** `STOP` has the documented effect, including while the supervisor waits for recovery.

`docs/design/spec.md:285-288` requires straight braking or zero Twist. `SafetyFilter.filter(x_hat, u_plan, t_meas, P_est=None, context=None)` stores even a finite stale state and dispatches both TERMINAL and STOP to `self.backup` (`src/safefilter/filter.py:257-266,299-324`). `DiffDriveBrake` actively counteracts velocity; `CentrelineBrake` steers toward the center. Those are useful terminal actions, not the stated emergency contract.

Offline reproducer: follow `tests/unit/test_diffdrive_casadi.py:15-38` with actuator lags 0.2/0.35 s, horizon 20, `dt_fine=.05`, `deadline_s=1`, `max_estimate_age_s=.1`, one distant disc `[10,0,0]` tiled across 21 stages, state `[0,0,0,.2,.1]`, proposal `[.2,.1]`, measurement ages `[0,1,0,0,0]`. Observed:

```text
NOMINAL ok 0 [0.2 0.1]
STOP stale_estimate -1 [-0.26    -0.65119]
STOP stale_estimate 0 [-0.26    -0.65119]
STOP stale_estimate 0 [-0.26    -0.65119]
NOMINAL recovered 0 [0.2 0.1]
```

The racing stale-input probe at `n=1 m`, `vx=4 m/s`, zero curvature returned `[-2500 N, -0.32175 rad]`. These are **library** observations. The ROS node has a separate freshness watchdog that already publishes zero; no live robot failure is inferred.

- [x] Add command assertions for STOP, not only mode assertions: `tests/unit/test_diffdrive_casadi.py`, `test_centreline_brake.py`, `test_filter_tightening.py`, and `ros2_ws/src/safefilter_ros/test/test_safefilter_node.py`. Cover stale/NaN, low certainty, solver status 1, recovery after three good solves, and normal TERMINAL behavior.
- [x] Define a model-specific emergency action distinct from terminal feedback in `filter.py`, the two brake controllers and their construction sites. Keep the public call signature compatible; do not assume a zero vector is safe for every model. Require zero Twist on all drive STOP ticks, straight bounded racing braking without reverse creep, and safe handling before any trustworthy measurement. Check `result.mode` before publishing in `safefilter_node.py:183-205`. Preserve recovery history; distinguish it from a watchdog reset. Validate in simulation only.
- [x] Independently reject nonfinite `dt_fine`, `dt_coarse`, `deadline_s` and `passthrough_tol` in `src/safefilter/config.py:50-78`. All four accepted NaN at construction; NaN grid values yielded a NaN horizon. `test_config_rejects_nonfinite_timing_and_tolerance` in `tests/unit/test_smoke.py` covers NaN and infinities; keep finite positive intervals/deadline and finite nonnegative tolerance.
- [x] Run `make verify-host`, `make verify`, then the M11 colcon/launch gate (A1). Require D43's 60 ms delayed braking regression to remain green (B4). Review `BACKUP_TAIL` separately: the implementation replays stored inputs without feedback (B5). Do not add unverified feedback gains or assert a theorem for this path.

## Phase 3 — Replay failures and measure useful progress

**How this serves the primary goal:** fewer violations must come from better driving rather than parking, omitted seeds, or changing the task.

- [ ] Retrieve original manifests and near-failure traces first. Reproduce **M8 0166** (step 1575, solver failure at 9.009 m/s), **Spielberg 0022** (step 4614, STOP drift at 0.023 m/s), and **shock 0002/0005/0009/0018/0025/0028** separately (`docs/results.md:218-248,291-296`). Use manifest seeds, not episode numbers; sharded and unsharded seed streams differ. Retain paired passing controls. Stop if the frozen baseline cannot be matched.
- [ ] Log raw status, slack, plan age, input applied after delay, estimate vs truth, velocity noise, certainty, margin components, intervention magnitude, and progress. Distinguish failure onset from first boundary crossing. Test a standstill hold under noisy velocity and 0–60 ms delay against the current D43 controller; reject regressions in braking distance or reverse motion. Don't assume the moving failure is a drift problem.
- [ ] Fix measurement before long sweeps. `final.yaml:8-24` allows 15,000 × 20 ms = 300 s for two laps. Hash-matched CSV lengths via `Track.from_csv(...).length_m` were 4,315.91 and 4,569.83 m: required mean speeds 28.77 and 30.47 m/s versus 9.2 m/s **soft** target. At 9.2 m/s budget at least 46,913/49,673 steps plus headroom. Keep old runs as fixed-duration progress evidence. For a distinct lap suite predeclare timeout and count nonfinishers. Don't infer lap loss from mean progress.
- [ ] Carry completion, seed, actual finish time, failure category and intervention cost from `run_mc.py:555-559,641-671` through `summarize_runs.py` to `stats.compare` and `make_figures.py`. Test finish, timeout, wraparound and missing-seed fixtures. Report paired completed-lap loss vs B4 and completion rate together. Separate hard infeasibility from nonzero solver statuses. Check `<6%` lap loss and `<0.5%` hard infeasibility only with those denominators.
- [ ] Before retraining, validate AUROC orientation (`1 - certainty`), split independence, wet labels and calibration using `benchmarks/eval_ensemble.py`, `src/safefilter/uncertainty/certainty.py` and `tests/unit/test_eval_ensemble.py`. Keep weak spread from relaxing constraints. Compare B2/L2L3 at thresholds 0.35/0.5/0.7/0.9 on development seeds; freeze selection before held-out testing. Require paired evidence per M7 and report adjusted p-values even when null. Do not switch the default to Minkowski based on 30 trials.

## Phase 4 — Verify time budgets and complete Demo 2

**How this serves the primary goal:** distinguish an offline feasibility result from a controller that reliably meets its time budget.

- [x] Verify the 8 ms library deadline covers filter entry through the supervision decision, not just solve time. C1 tests a fast solve with deliberately slow preprocessing. The offline suites keep their 120 s deadline.
- [ ] A 50 Hz loop has 20 ms total. Instrument preprocessing, tightening, solve, backup and publication on the designated workstation before claiming simulation real-time performance.
- [ ] Profile `benchmarks/run_mc.py:159-230` and `src/safefilter/tightening/{ensemble_tube,estimator,latency}.py` first. Reuse identical linearizations only where inputs and stage match. Compare per-stage margins, control, fallback and replay outcomes to reference. Gate on workstation full-step median <6 ms (M8), report p95/p99/max and misses. A faster median alone is insufficient.
- [ ] For M11, add verified contact/clearance measurements, command timestamps, per-tick filter duration, and CSV export alongside `trial_runner.py` manifests and `tb3_trial.launch.py:100-120` bags. Test known contact, clear path, missing telemetry, stopped costmap updates and paused simulation time. A goal result is not collision evidence. Verify that the intended estimator/latency modules are really wired; passing covariance alone does not enable a module.
- [ ] With workstation authorization, pilot one matched scenario in each existing mode (`unfiltered`, `filtered`, `unfiltered-delay`, `filtered-delay`) using `docker/docker-compose.yml`. Check actual delay 40–80 ms for delayed modes, Collision Monitor routing and real scenario diversity. Only then run 30 matched cases × 4. Retain failures, MCAP, CSV and manifests; require ≥50 Hz, p99 <12 ms and zero filtered collisions with meaningful unfiltered comparison. No hardware.

## Phase 5 — Verify and release only supported claims

**How this serves the primary goal:** every number in the release corresponds to the tested revision, task, and uncertainty bound.

- [ ] Run Phase 1 regression checks, `make verify-host`, Docker `make verify`, relevant optional suites and ROS tests. Inspect skips. Baseline here: 259 passed, 160 skipped on the host after `uv sync --locked --extra dev`. No full sweep or Gazebo results generated in this assessment.
- [ ] Freeze policy/ensemble, environment, code and validation seeds. Pilot before paid compute; repeat only affected suites. For M8 predeclare ≥299 independent delayed episodes per chosen variant with zero violations. `benchmarks/stats.py:22-39` gives upper 95% bounds of **1.5715% one-sided / 1.8431% two-sided** for 1/300. At 0/299 the one-sided upper is 0.9969%, two-sided 1.2262%; use at least 368 zero-event episodes if requiring a two-sided upper below 1%. Do not pool variants, retry failures away, or change the interval after looking.
- [ ] Rebuild tables from logs, audit sample counts and failed seeds, and check all plot axes and inputs. Keep M12 estimates and null findings explicit. Verify `uv build`, clean wheel import/version, `uv run --extra docs zensical build`, `uv run --extra viz pytest -q tests/unit/test_notebooks.py`, actual Colab Run All and Pages. Finish the six-page report, nine slides and ≤90-second video after results stabilize. Record commands, hashes, hardware and evidence links in `STATUS.md`; owner decides sign-off and publication. If a gate fails, publish limitations only under the appropriate preview status.

## Execution and budget

**Recommended first delivery: direct Fusion Standard.** Use one fresh interactive Auto session with `fusionTier: "standard"` and default reasoning effort. From the repository root, start `copilot --model auto --mode interactive --max-ai-credits 45`. Reserve a separate 30 AI credits (AIC) for an independent read-only review. No automatic retries, paid waiting or parallel writers.

| Route (choose one) | Writer | Reviewer | Planned allowance |
|---|---|---|---|
| Direct Fusion Standard | Auto, 45 AIC | Separate review, 30 AIC | 75 AIC |
| Optional fixed-model bundle `balanced --hard` | MAI Code 2 high, 45 AIC | Sonnet 5.5 high, 30 AIC | 75 AIC |
| Optional fixed-model bundle `priority --hard` | Sonnet 5.5 high, 60 AIC | MAI Code 2 high, 30 AIC | 90 AIC |

These are soft per-session limits for one patch, not measured costs or a project-wide budget. Check `/limits` and `/usage`; at 75% use, finish checks and report. A response may overshoot the cap. If usage is unavailable or the patch is blocked, stop rather than retrying. Compare actual AIC per accepted result, including failures, before funding more work.

The optional bundle pins model families and does not select Fusion. Auto cannot guarantee an opposite-family review. If that independence is required, choose the fixed pairing before implementation or obtain qualified human review. For emergency control changes require a controls reviewer. Keep one controller per checkout and reconcile historical D26 before changing automation. Host-only checks skip acados and ROS; require the corresponding Docker/colcon evidence. Offline acceptance is not milestone sign-off.

**First worker brief:** “Reproduce loss of missing seed 43 after summarization with a planned two-seed fixture. Make the same run produce identical missing/failed seeds and adverse counts before and after summary generation. Preserve observed violation semantics, standalone inputs, and duplicate checks. No controller changes, training, cluster jobs, publication, or milestone sign-off.”
