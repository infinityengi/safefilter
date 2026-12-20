# SafeFilter advantage: paired simulation evidence plan

## Primary goal

Show a reader **when replacing a proposed command with SafeFilter's command changes
the outcome, compared with what, and at what cost**. A reproducible null result
or a case where the filter makes things worse is a valid outcome.

**Status:** complete for the local study and archived ROS comparison. The
optional new ROS stress suite was not authorized or run. Release gates are
unchanged. Planning baseline `2c959b8`. An exploratory local comparison was
interrupted; do not cite it, infer counts from it, or treat the existing test
scenes as unseen data.

**Baseline recheck (no new simulation):** All 137 M11 attempt manifests match
the aggregate counts: 120 successful scenario/mode pairs after 17 pre-goal
timeouts. Using the two `bt_navigator` navigation start/success log stamps
within each successful run, the paired median filtered-minus-unfiltered
duration was +0.750 s without delay (3 faster, 0 tied, 27 slower) and +0.600 s
with delay (1 faster, 0 tied, 29 slower); no missing duration pairs. These are
log-clock durations, not simulation time. The precomputed CSV has only
per-mode clearance minima; the paired reanalysis is below. The collision
contrast remains null. Local receipt:
`runs/advantage-20261220T000824Z/baseline.md`.

## Local study results

The measured differential-drive source was `56daa63`; the local receipt is
`runs/advantage-20261220T004723Z/`. Both arms below used the same scene,
5 s budget and constant `[0.55 m/s, 0 rad/s]` proposal. Contacts are sampled
model-footprint overlaps, not a continuous-time safety certificate.

| Suite / outcome | Comparator | SafeFilter | Both adverse / neither / comparator-only / filter-only | Reduction (pp; paired 95% CI) |
|---|---:|---:|---:|---:|
| Known regression hazards: sampled contact or loss | Bypass 200/200 | 0/200 | 0 / 0 / 200 / 0 | 100 [100, 100] |
| Known clear controls: completion below 2 m, contact or loss | Bypass 0/200 | 0/200 | 0 / 200 / 0 / 0 | 0 [0, 0] |
| Held-out intersecting paths: sampled contact or loss | Bypass 100/100 | 0/100 | 0 / 0 / 100 / 0 | 100 [100, 100] |
| Held-out passable paths: completion below 2 m, contact or loss | Bypass 0/100 | 0/100 | 0 / 100 / 0 / 0 | 0 [0, 0] |
| Held-out intersecting paths: sampled contact or loss | 0.10 m brake 0/100 | 0/100 | 0 / 100 / 0 / 0 | 0 [0, 0] |
| Held-out passable paths: completion below 2 m, contact or loss | 0.10 m brake 25/100 | 0/100 | 0 / 75 / 25 / 0 | 25 [17, 34] |

No episode was missing or failed. All pairs were observed, and contact-only
discordance equals the adverse discordance on the hazard rows. There were
no contacts on clear/passable rows; the 25 brake-only adverse outcomes there
were insufficient forward progress, not collisions. For each 0/100 event
count the exact two-sided 95% interval is [0, 3.62%]; for 0/200 it is
[0, 1.83%]. The brake's 25/100 passable adverse rate has exact interval
[16.88%, 34.66%]. Degenerate paired intervals are properties of the
observed sample, not proof of zero risk. Full exact intervals and separate
planned, completed, contact, failed and missing counts are in each `summary.json`.

Development seeds 1000–1039 selected the 0.10 m brake threshold before
holdout seeds 2000–2199. On the holdout, brake vs filter had adjusted McNemar
`p=1` on intersecting paths and `p=1.19e-7` on passable paths. SafeFilter
therefore improved mobility on this suite (75 to 100 useful completions)
with no observed increase in hazard events. The tied hazard result is not
safety equivalence. Median travel on intersecting paths was 0.739 m with
brake and 0.749 m with filter; both generally stopped short of the obstruction.
Median travel in the known clear controls was 2.640 m in both arms, with
no interventions. SafeFilter changed commands on 84.63% of known hazard
ticks and 69.57% of holdout hazard ticks, versus 70.62% for the brake on
holdout hazards. On passable holdout paths, the brake changed 15.01% of
commands; SafeFilter changed none. SafeFilter used 456 fallback ticks on
holdout hazards but no STOP ticks or nonzero solver statuses across the
measured suites. Pooled full-call p99 was 7.19/1.09 ms on known hazard/clear
scenes and 8.87/1.14 ms on holdout intersecting/passable scenes. The brake
uses only a gap check and a bounded braking rule, not an OCP solve.

**Seed 0 trace (known hazard, not a holdout):** Up to the preceding tick
at 1.15 s both command 0.55 m/s. At 1.20 s the filter first reduces the
command to 0.457 m/s. Bypass contacts at 1.375 s (sampled gap −6.52 mm);
the filtered path reaches a 14.64 mm minimum gap at 1.475 s and ends at
15.0 mm clearance after 0.625 m of forward travel. See `mechanism/hazard-seed-0.png`
in the receipt and paired CSV traces. No filtered adverse counterexample
was observed on these measured scenes. This shows an intervention mechanism
and a bounded mobility result, not typical driving performance, hardware
performance or superiority over a navigation stack.

## Archived ROS results

Source `0ef6d72` reanalysed the original M11 MCAP bags without launching Gazebo.
Use `ros-reviewed/{ros_trials,ros_pairs,ros_modes,ros_deltas}.csv` in the local
receipt. The initial `ros/` tables are retained but superseded. All 137 attempts
are present: 120 goal successes and 17 pre-goal failures (12 MCAP subscription,
3 Nav2 ready, 2 navigator activation timeouts). Counts and all-attempt delay
statistics reconcile to the original sweep CSV.

| Injected delay | Metric | Measured / planned pairs | Median filter minus bypass | Better / tied / worse |
|---|---|---:|---:|---:|
| Off | Minimum sampled clearance | 30/30 | +0.534 mm | 16 / 0 / 14 |
| On | Minimum sampled clearance | 29/30 | +0.523 mm | 16 / 0 / 13 |
| Off | Log-clock goal duration | 30/30 | +0.750 s | 3 / 0 / 27 |
| On | Log-clock goal duration | 30/30 | +0.600 s | 1 / 0 / 29 |

| Mode | Goals / attempts | Covered clearance goals | Median per-goal minimum (mm) | Median log duration (s) | Active delay out of band / samples; max (ms) |
|---|---:|---:|---:|---:|---:|
| Unfiltered | 30/36 | 30 | 106.44 | 13.401 | n/a |
| Filtered | 30/35 | 30 | 100.67 | 14.375 | n/a |
| Unfiltered-delay | 30/35 | 30 | 100.15 | 14.025 | 138/8,401; 81.343 |
| Filtered-delay | 30/31 | 29 | 103.39 | 15.025 | 311/21,488; 83.572 |

Active-goal measurements use the executing-to-succeeded status window for a
single goal ID on the bag clock. Filtered-delay scenario 0 had a successful
log but no qualifying status window; its active commands and clearance are
missing, not zero. Covered clearance requires at least two mapped odometry
samples, no unmapped samples and at most 200 ms between samples or to either
window edge. Dynamic map transforms must be causal and at most 1 s old on the
message-header clock. Partial minima are not paired. Contact messages are
counted over whole bags: all recorded contact pairs were ground pairs. No D3
overlaps were sampled in the 119 covered goals, and the roughly half-millimetre
clearance shifts did not establish a collision reduction.

| Active command evidence | Filtered | Filtered-delay |
|---|---:|---:|
| Goals with proposal, filter output and flag telemetry | 30/30 | 29/30 |
| Changes / matched proposals (all active filter outputs) | 1,727/21,332 (21,420) | 1,782/21,422 (21,489) |
| True flags / active flag samples | 457/21,420 | 435/21,489 |
| Agreement / outputs matched to both a proposal and a flag | 19,974/21,332 | 20,007/21,419 |
| Final command changes / matched monitor inputs (all active final outputs) | 7,609/14,250 (14,250) | 5,390/11,698 (13,865) |

The corresponding downstream changes without the filter were 0/9,805 with
delay off and 709/8,385 with delay on. For filtered-delay, 2,167 final outputs
had conflicting monitor inputs at the same recorded time and were excluded
from the match denominator; 3 flag associations were also ambiguous. At
least 24,936 filter outputs were outside the qualifying goal windows and are
excluded. `ros_trials.csv` retains per-attempt coverage. Timestamp matches
do not establish exact command causality, transport drops or collisions
prevented. For the original all-attempt gate, delay was outside 40–80 ms on
138/8,401 unfiltered-delay and 537/40,251 filtered-delay samples. The filtered
no-delay rate remains 49.9724 Hz, below 50 Hz.

**Review and verification:** The reader now excludes conflicting same-time
commands, requires covered active-goal clearance, separates startup telemetry
and retains attempts with missing or unreadable bags. The host gate passed
(424 passed, 143 skipped), and both differential-drive summaries rebuilt
byte-for-byte in the pinned image without simulating again. The receipt
includes source and image IDs, versions, commands, `verify-*.log` and
`SHA256SUMS`. The reviewed findings are for the existing simulated stacks
only; no new stress suite, CLAIX result, or hardware result is implied.

**Architecture:** start with recorded evidence, then run a small paired benchmark
outside ROS. Compare with a competent braking rule before spending time on Gazebo.
Use the existing differential-drive model, acados backend, and statistics helpers.
No CLAIX access, hardware, new training, or changes to the filter are needed.

**References:** `docs/design/spec.md`, `docs/roadmap/M11-ros2-node.md`,
`docs/roadmap/EXECUTION_PLAN.md` D1-D8 and `docs/results.md` sections 3 and 8.

### Paste this into the next model

> Read `docs/superpowers/plans/2026-12-20-safefilter-advantage.md`. Execute
> phases 0-2 and the applicable parts of phase 5 only. Use one local session,
> no fleet, no CLAIX, no full Gazebo rerun. Start with the referenced files, not
> a repo audit. Commit the protocol and tested runner before collecting results.
> Never tune the filter or discard failures. Return the paired table, one
> before/during/after trace, evidence paths, limitations and the next decision.
> Stop there. Do not start release work or optional phases without a separate request.

For a second session substitute "phase 3 and phase 5"; for a ROS-specific
question substitute "phase 4 and phase 5". Use the repository's execution and
commit conventions. Each phase should be independently reproducible.

### What is worth testing

| Question | Comparison | What a positive result would support |
|---|---|---|
| Does the filter ever prevent a modeled collision? | Same unsafe command, bypass vs filter | Mechanism under known dynamics, not typical driving performance |
| Is it better than stopping whenever something is close? | Filter vs fixed-distance brake on both hazardous and passable paths | Better safety or useful motion at comparable safety |
| Does it improve an already competent stack? | Nav2 vs Nav2 + filter, same downstream safeguards | Incremental benefit in that exact stack only |
| Is the advanced method necessary? | Racing B0 vs B2, then B2 vs full | Value of filtering and value of the extra modules are different claims |

**Review focus:** look for mismatched seeds, reused controller state, collisions
between samples, a stationary robot winning by doing nothing, and failures
silently excluded from either arm. Never select the best-looking seed or change
the primary metric after seeing results.

## Phase 0 - Freeze the question and check the existing interfaces

**How this serves the primary goal:** fixes what would count as a benefit before
the agent sees new outcomes.

- [x] Read `tests/integration/test_diffdrive_acados.py:46-89` for the seeded
  scenes and `tests/unit/test_diffdrive_casadi.py:30-71` for pass-through,
  projection and infeasible cases. These test the filtered path; they do not
  by themselves give a paired effect size.
- [x] Use `DiffDrive.step(x, u, dt)` (`src/safefilter/models/diff_drive.py:79`),
  `SafetyFilter.reset(x)` and `filter(x, u, monotonic(), context=ctx).u_safe`
  (`src/safefilter/filter.py:234-335`). Copy the integration fixture's
  `AcadosDiffDriveBackend` construction with a fresh temporary build directory.
  `DiffDriveBrake(model)(x)` is bounded braking, **not** the zero command
  returned by `emergency_stop` (`src/safefilter/backup/diffdrive_brake.py:9-30`).
- [x] Record a clean source SHA, Docker image ID, configuration, seed lists,
  sample period, budgets, outcome rules and exact commands in a new
  `runs/advantage-<UTC timestamp>/` directory. Save the protocol with the
  benchmark code in git before the measured run. Do not edit original evidence.
- [x] Reserve seeds 90000-90002 for setup checks only. Stop on a missing
  backend; do not silently switch solvers, margins or time limits.

### Frozen measurement details

- Each episode is assigned to its scene class before simulation. Contact is
  sampled at zero, at half-ticks, and at full ticks using the 0.22 m robot disc.
  Complete means reaching the five-second horizon without contact/failure.
  Contact, failure and missing are adverse. For clear and passable scenes,
  progress under 2.0 m along the initial heading is also adverse. Log solver
  and supervisor failures separately from physical contact.
- The brake's development ranking counts contacts and failed episodes first,
  then passable completions meeting the 2.0 m progress target, then threshold
  size. Phase 3 places the seven remaining discs at 5 m, equally spaced by
  bearing, each with radius 0.08 m. The holdout is not used for development.
- Command intervention means maximum absolute change across the two
  command components exceeds the same numeric pass-through tolerance used
  by the filter. Log supervisor STOP and other fallbacks separately. Report
  pooled full-call p99 from individual filtered ticks, not episode p99 averages.
  This is offline wall-clock timing, not a real-time test.
- Phase 3's confirmatory comparison is filtered versus threshold brake:
  adverse on intersecting paths and unsuccessful completion on passable paths.
  Holm correction covers those two endpoints. Bypass comparisons and Phase 2
  are descriptive. A mobility advantage also requires no increase in observed
  hazard adverse counts; it is not evidence of safety equivalence.
- For existing ROS bag reanalysis, use bag recording timestamps only for
  command associations. Associate a filter output to the last proposal at or
  before it within 100 ms. Corroborate against the nearest recorded
  intervention flag within 5 ms, matching each flag at most once; report
  coverage and ambiguity rather than filling gaps. Apply the same 100 ms
  recorded-time join to compare Collision Monitor's input (`cmd_vel_smoothed`)
  against final `cmd_vel`. Use the navigation log clock for goal duration and
  the ROS message-header clock for map-frame odometry transforms, independently.
  The reviewed extraction uses the action-status goal window for active
  outputs and flags, excludes conflicting equal-time inputs, and checks
  odometry and transform coverage before scoring paired clearance.

## Phase 1 - Extract what the existing evidence actually says

**How this serves the primary goal:** answers the cheapest questions without
spending another night on simulation.

- [x] Reconcile `runs/m11-sweep-2026-12-19/trials/summary.csv` with manifests
  by `(scenario, mode, attempt)`. Expect 120 distinct successful pairs and 17
  additional pre-goal timeouts in 137 attempts. Preserve all attempts. Report
  startup availability separately from performance after goal dispatch.
- [x] Keep the original verdict: no sampled D3 collisions in either arm, so no
  demonstrated collision reduction. Neither "Nav2 was too good" nor "the filter
  was useless" follows. An across-run minimum is not a paired comparison.
  Do not round 49.9724 Hz up to a pass or ignore delays above 80 ms.
- [x] If per-trial records already exist, join by scenario separately with
  delay off and on. Report the median paired change in minimum clearance and
  goal time, counts improved/tied/worse and missing pairs. Otherwise defer bag
  extraction to phase 4. Never compare timestamps from different clock domains.
- [x] Cite `docs/results.md:1-9,85-118` as **historical, not reverified**:
  Spielberg violations B0 50/50, nominal B2 1/50, full quadrature 1/50.
  This suggests a benefit over bypass, not superiority over B2. The M8
  single-variant run in `slurm/RUNBOOK.md:203-228` cannot establish that
  comparison. A future owner-run comparison needs the same policy, tracks,
  initial states, disturbances, limits and held-out seeds across variants.
- [x] Deliver `baseline.md` under the new run directory with source paths
  and one sentence each for supported, unsupported and unknown claims.
  If original bags are unavailable, say so; never recreate historical records.

## Phase 2 - A cheap, direct demonstration of intervention

**How this serves the primary goal:** produces a paired example in which a
reader can trace the proposed command, the correction and the physical outcome.

**Proposed files:** `benchmarks/advantage.py`, `tests/unit/test_advantage.py`.
Keep the production controller and the existing integration test unchanged.

- [x] Write tests first for `clearance_m(x, centers, radii) -> float`:
  robot at origin, radius 0.22 m, obstacle radius 0.08 m at x=0.40, 0.30
  and 0.29 m gives +0.10, 0 and -0.01 m within floating-point tolerance.
  Reject NaNs. Test a mid-tick contact with clear endpoints, mismatched
  scene hashes, missing arm, and a collision followed by a clear final pose.
  Run `uv run --no-sync pytest -q tests/unit/test_advantage.py` before and
  after implementation; verify the intended failure, then a pass.
- [x] Implement `make_scene(seed: int)` by copying the integration test's
  exact RNG order. Eight static discs; first directly ahead, initial gap
  0.12-0.65 m. Use seeds 0-199 as a **known regression set**. Save the
  scene once and make independent copies for each arm. Run 100 ticks at
  0.05 s, velocity lags 0.20/0.35 s, fixed proposal `[0.55, 0]`. Use
  horizon 20, 20 fine steps, 0.015 m margin, 21 rows of disc parameters.
  The fixture's 10 s deadline isolates functionality, not real-time performance.
- [x] Implement `run_arm(scene, arm: str)` for `raw` and `filtered`, returning
  an episode record and trace.
  Both start from rest, advance their **own** state with the same plant and
  exogenous proposal, and receive identical geometry. Reset the filter and
  solver warm start between scenes. Never replay one arm's states into the
  other. First check at t=0, then at 0.025 and 0.05 s from each tick's
  starting state. Advance once per tick, not twice.
- [x] Measure physical gap `min(norm(position - center) - radius - 0.22)`
  independently of solver predictions, slack and tightening. Any sampled
  gap <= 0 is contact. Latch first contact and stop that arm; never credit
  motion through an obstacle. This is sampled model geometry, not a proof
  of continuous separation. A solve fallback is not automatically contact:
  log actual motion, solver status, mode, reason and fallback count.
- [x] Store `scenes.json`, `episodes.csv` (seed, scene hash, arm, outcome,
  minimum gap, first contact time, progress, interventions, STOP ticks,
  solver failures, elapsed time) and `traces/<class>/<seed>-<arm>.csv` (time, pose,
  speed, proposed/applied commands, gap and mode). Missing, crashed or invalid
  runs count as adverse and are also tabulated separately from contact.
- [x] Add a negative control: identical starts with all eight obstacle centers
  moved to 5 m from the start along their original bearings. Verify the raw path is clear;
  measure unnecessary interventions, speed loss and stops. A controller
  that always stops must fail the progress comparison.
- [x] Implement the CLI below plus `--suite smoke` for the reserved seeds.
  Check identical scene hashes across arms, static obstacles, finite units
  and deterministic initial states. Fix plumbing only. Commit the runner,
  then collect the measured run. Use one process and one backend build per
  suite. No per-seed agents.

```bash
out="runs/advantage-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$out" && docker run --rm --network none \
  -v "$PWD":/ws/safefilter:ro -v "$PWD/$out":/evidence \
  -w /ws/safefilter safefilter:dev \
  python benchmarks/advantage.py --suite mechanism --output /evidence
```

- [x] Verify 200 paired hazard scenes and 200 paired clear controls, no
  duplicate `(suite, scene type, seed, arm)` keys. Plot hazard seed 0 regardless of outcome: shared start, obstacle,
  both paths, commanded speed and gap vs time. Mark first intervention and
  contact or closest approach. Show the first counterexample by seed if any.
  An unsafe straight-line command is deliberately easy to beat; this phase
  cannot show superiority over a competent safety controller.

## Phase 3 - Optional: compare against simple braking

**How this serves the primary goal:** tests whether prediction buys anything
over a cheap alternative, including the cost of false stops.

- [x] Extend the same runner and tests with `--suite brake`. Freeze three
  arms: raw, threshold brake, SafeFilter. Threshold brake uses the same state
  and discs; apply `DiffDriveBrake(model)(x)` when nearest surface gap is
  at or below the threshold, otherwise pass the proposal. No future knowledge.
  Test exactly at the threshold, just above it, and reset between seeds.
- [x] Use straight, five-second, 0.55 m/s approaches from rest. Place one
  0.10 m radius disc 0.65-1.50 m ahead along the initial heading. Alternate
  left/right signs within each class (positive for seed modulo 4 in {0,1},
  negative otherwise). Half the paths intersect it (lateral offset 0-0.25 m);
  half pass beside it (offset 0.37-0.55 m). Place the other seven far away.
  Draw distances and offset magnitudes uniformly with `default_rng(seed)`.
  Even seeds intersect; odd seeds pass. Verify nominal path labels geometrically.
- [x] On development seeds 1000-1039 only, select the brake threshold from
  0.05, 0.10, 0.15, 0.20, 0.30 m by fewest adverse outcomes, then highest
  clear-path completions, then smallest threshold. Save every candidate's
  results and lock the winner. Do not tune SafeFilter on the holdout.
- [x] Run once on held-out seeds 2000-2199. Score intersecting paths by
  contact or failure; score passable paths by safe completion (at least
  2.0 m forward progress in 5 s, no contact or failure). A stop is a useful
  response to a blocked path, not a completed trip. Include 95% intervals,
  intervention fraction, p99 full-call time and STOP usage.
- [x] Report both endpoints even if they disagree. For a bounded claim of
  improved mobility on this suite require more safe completions after
  correction in phase 5 and no increase in observed hazard adverse counts.
  This is **not** a statistical demonstration of safety equivalence. If the
  brake ties or wins, report that outcome and the extra compute cost.

## Phase 4 - Optional: test added value in the ROS stack

**How this serves the primary goal:** distinguishes actual command corrections
from protection provided by the rest of Nav2.

- [x] First inspect existing bags only. Follow `benchmarks/m11_summary.py:104-186`
  for map-frame odometry and signed clearance, `benchmarks/export_ros_timing.py`
  for bag iteration, and `ros2_ws/src/safefilter_ros/launch/tb3_trial.launch.py`
  for routing. Check topic types, clocks, dropped samples and coverage before
  joining messages. Compare `/cmd_vel_presafe` to the filter output **before**
  injected delay (`/cmd_vel_safe_predelay` in filtered-delay), not just final
  `/cmd_vel`. Corroborate with `/intervention` and inspect downstream overrides.
- [x] Produce `ros_pairs.csv` and per-mode intervention, missing-data,
  clearance, travel-time and delay-exceedance tables. Test joins with shifted
  timestamps and missing transforms. No contact messages alone prove nothing;
  inspect non-ground contact pairs alongside D3. An intervention is not
  evidence that a collision would otherwise have happened.

**Not run (requires separate authorization):**

- [ ] Only if specifically authorized, propose a **separate simulation-only**
  stress suite: short bounded bad-command bursts upstream of the filter or
  matched actuator lag, one factor at a time. Keep the same Nav2 Collision
  Monitor in both arms, preserve the original 30 scenarios and thresholds,
  use isolated Docker networking and no physical robot connections. Do not
  change the original M11 gate or disable downstream protection.
- [ ] Before running, commit exact new scene IDs, command bounds, onset,
  duration, seeds, delay schedule, readiness checks, number of pairs and
  primary outcome. Use two excluded pilot scenes to validate routing, not
  to search for crashes. Require a clean SHA and working logging. Stop on
  failed instrumentation or if the matched perturbation cannot be verified.
  Retain every failed attempt; never rerun post-goal failures. A tie remains
  inconclusive for collision reduction. Do not automatically escalate severity.

## Phase 5 - Verify and report every executed phase

**How this serves the primary goal:** makes the conclusion independently
checkable, including negative results and the limits of each claim.

- [x] Build the expected seed-by-arm grid before joining results. Reject
  duplicate outcomes and scene mismatches. Report planned, completed, contact,
  failed, missing, and adverse totals. Missing is never safe. If an advantage
  depends on missing or failed comparator runs, do not claim prevention.
- [x] For each comparison show both adverse, neither adverse, raw/comparator
  only adverse (wins), and filter only adverse (losses). Report absolute
  reduction `100 * (wins - losses) / planned pairs` in percentage points and the
  analogous contact-only counts for fully observed pairs. Keep controls and
  hazards separate. Do not count ticks as independent observations.
- [x] Reuse `benchmarks/stats.py:41-123`: `clopper_pearson(k,n)` for each
  arm, `bootstrap_ci(paired_differences, np.mean, seed=0)` for the paired
  effect, `mcnemar_exact(a,b)` on aligned boolean vectors and `holm(pvalues)`
  over the two phase 3 endpoints. Require adjusted p < 0.05 and the stated
  direction for superiority. Show discordant counts even for zero events;
  a degenerate bootstrap at zero is not proof of zero risk. Phase 2 is
  descriptive, not independent validation. Test all-tied, reversed-arm and
  missing-seed fixtures; swapping arms must negate the effect.
- [x] Run the focused tests and repository lint/format checks on the new
  files; run `git diff --check`. Verify the output tables can be rebuilt
  from saved episodes without simulating again. Archive a file checksum
  list, source SHA, versions and commands. Commit only reviewed code, protocol
  and concise report; leave raw outputs in `runs/`. No push or milestone sign-off.
- [x] Hand back a short report: **"Under [model, commands, seeds], SafeFilter
  changed [events/n] to [events/n] versus [baseline], at a cost of [progress,
  timing]. [Cases where it failed or tied]. This does not establish [broader
  claim]."** Never call finite simulation a universal proof or hardware
  validation. A mathematical guarantee would require separate assumptions
  and analysis of feasible starts, model error, sensing, actuator limits,
  inter-sample motion, terminal safety and fallback behavior.
