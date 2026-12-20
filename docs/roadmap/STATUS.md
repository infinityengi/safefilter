# Roadmap status

The **only** place milestone status lives. Agents: follow the ledger in
[EXECUTION_PLAN.md](EXECUTION_PLAN.md) for what to do next; record milestone evidence here.
For complete CLAIX-23 run provenance and full tables see [Benchmark results](../results.md).

**States:** `todo` → `in-progress` → `agent-done` (agent gate passed; no evidence gate) or
`awaiting-compute` (agent gate passed; evidence gate still to run) → `done` (**user only**,
after the evidence gate) · `blocked` (write why in Notes).

| # | Card | Build-plan phase | Prereqs | Status | Notes |
|---|---|---|---|---|---|
| M0 | [Toolchain](M00-toolchain.md) | 1 | — | agent-done | acados v0.6.1 image + minimal example verified locally. Release plan records green CI at `751bab5`; see evidence notes below. |
| M1 | [Toy PSF](M01-toy-psf.md) | 2 | M0 | agent-done | make verify-host: 102 passed, 4 skipped (acados, host); Docker: toy PSF 500 feasible starts x 200 steps passed, CasADi-vs-acados agreement passed |
| M2 | [Vehicle model + track](M02-vehicle-and-track.md) | 1 | M0 | agent-done | Track fetch verified 4 files; 31 targeted tests passed; ruff and mypy clean |
| M3 | [Pendulum reproduction](M03-pendulum-reproduction.md) | 2 | M1 | agent-done | Seeds 0–199: 117/200 unfiltered rollouts violated constraints; 0/200 filtered. Safe-policy pass-through passed. |
| M4 | [Evaluation harness](M04-eval-harness.md) | 1/4 | M1, M2 | agent-done | Host: 146 passed, 9 skipped; determinism: 1 passed. Smoke: 1.581 s and 1.584 s wall time; 4/4 step Parquet hashes matched; 8/8 manifests present. |
| M5 | [RL driver](M05-rl-driver.md) | 4 | M2, M4 | awaiting-compute | SAC smoke (seed 0): 20,000 timesteps; checkpoint SHA-256 `604cec1fa28f0f57c6a06644b07346e394dedc8480421b5b986786fa691348a4`; mean progress 53.123756179448264 → 81.40313699946944 m/episode (first/last 8 episodes); RL: 12 passed, 1 skipped; unfiltered harness: 0/2 violations (0%). **CLAIX (`6622693`/`6622694`, 2026-12-17):** 3 seeds × 500k steps trained; all 3 seeds 50/50 unfiltered violations; `seed_1` (6.217 m/s) pinned (`e0435598...`). |
| M6 | [Ensemble](M06-ensemble.md) | 3 | M2, M4 | awaiting-compute | Agent gate: 20,000 transitions, 5 epochs; NumPy-vs-torch max abs error 8.673617379884035e-18; synthetic marginal coverage 94.975 %, 95.075 %, 94.865 %; single-thread median inference 0.342644 ms. **CLAIX (`6642778`, 2026-12-17):** 80 epochs (`weights.npz` `d03dcfd1...`); joint Bonferroni coverage `0.952` (target `[0.935, 0.965]`); OOD AUROC `0.573` Hockenheim / `0.214` Nuerburgring / `0.075` wet flagged in [results](../results.md). |
| M7 | [Uncertainty tightening](M07-uncertainty-tightening.md) | 2/3 | M3, M5, M6 | awaiting-compute | Agent gate: `make verify`: 335 passed, 19 skipped; tightening smoke: 3 passed. `{"variant": "B2_nominal_psf", "episodes": 10, "steps": 80, "margin_min_m": 0.0, "margin_mean_m": 0.0, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`; `{"variant": "L0", "episodes": 10, "steps": 80, "margin_min_m": 0.03, "margin_mean_m": 0.02999999999999999, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`; `{"variant": "L1", "episodes": 10, "steps": 80, "margin_min_m": 0.9306060813955312, "margin_mean_m": 0.9306060813955301, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`; `{"variant": "L2L3", "episodes": 10, "steps": 80, "margin_min_m": 0.0016239757239228769, "margin_mean_m": 0.003150319787419604, "solver_failures": 0, "nonzero_status_steps": 0, "non_nominal_steps": 0}`. Ensemble SHA-256: `add651ab7a50aac98278561153cd5b8ddfcb35b2e5a7b5b1fb05b69a4bb2958c`. **CLAIX shock sweep (`6688395`/`6665307`, 2026-12-18):** see M12 & [results](../results.md). |
| M8 | [Latency + estimator tightening](M08-latency-estimator-tightening.md) | 3 | M7 | awaiting-compute | Agent gate exited 0 (`make verify`: 386 passed, 19 skipped). Each smoke variant ran 10 episodes (80 steps) with finite margins and 0 solver failures, nonzero-status steps, non-nominal steps, or violations. Results (`margin_min_m`, `margin_mean_m`, `step_time_p50_ms`): `L2L3` (0.0016164547800784496, 0.00315476444466582, 10.62189499498345); `M_full_quad` (0.030901236390105863, 0.05525780664712626, 14.912005484802648); `M_full_mink` (0.030901236390105863, 0.05533066214794199, 14.958648011088371); `A2_no_lat` (0.030901236390105863, 0.05525759998284611, 14.963470021029934); `A3_no_est` (0.0016181636893623716, 0.0031571737207247595, 14.487400971120223). **CLAIX (`6647517` `m8_evidence` + `6688396` `covariance_misscaling`):** 300×7=2,100 eps (`1/300 = 0.33%`, p50 `9.06–9.43 ms`) and 50×3=150 eps (`1/50` vs `2/50` at 2×/0.5× cov). See [results](../results.md). |
| M9 | [Baselines](M09-baselines.md) | 2 | M4 | agent-done | `make verify`: 168 passed, 15 skipped. Smoke: 5 variants (B0–B4), 2 shared episode seeds per variant (master seed 42), 10 episodes with matching schemas. M12's historical CLAIX results report B0–B4 (D42 `B3` acados, compiled `B4`). |
| M10 | [Packaging + docs](M10-packaging-docs.md) | 6 | M1 | awaiting-compute | Historical agent gate exited 0: sdist and wheel built, wheel printed `0.0.1`, and docs built without warnings. At `86121a0`, `uv build` produced the `0.1.0` sdist/wheel, `/tmp/wh` imported `0.1.0`, and `tests/unit/test_notebooks.py` passed (1 test). Strict docs build passes locally. Colab Run All and GitHub Pages deployment remain unverified. |
| M11 | [ROS 2 node](M11-ros2-node.md) | 5 | M1 | awaiting-compute | Agent gate passed: colcon 4 tests, 0 errors/failures/skips; max watchdog latency after timeout 8.31 ms (odometry), 18.95 ms (command). Local 120-run Gazebo matrix complete (results §8); gate partly missed. |
| M12 | [Final experiments + video](M12-final-experiments.md) | 4/6 | M8, M9, M10, M11 | awaiting-compute | Prior `final_smoke`: 13 variants × 2 episodes (16 steps per variant); all 12 filtered variants had 0 solver failures, nonzero-status steps and non-nominal steps. B0 reported the unfiltered status `-1`. **Historical CLAIX Demo 1 (not reverified):** Spielberg `M_full_quad` 1/50, Hockenheim 0/50, Shock 6/30 (`M_full_mink` 2/30). Local Demo 2 results are in [§8](../results.md#8-m11-ros-2-gazebo-trials-simulation-local-pc). [Report](../assets/report.pdf), [slides](../assets/slides.pdf), [19-second reel](../assets/demo.mp4) are ready for owner review. |

## Phase 0 evidence-gate notes (2026-12-19)

This local audit uses [Release plan: Phase 0](RELEASE_PLAN.md#phase-0-reconcile-evidence-before-spending),
the M0–M12 cards above, and [historical benchmark results](../results.md).
[D3–D5](../design/decisions.md) keep design numbers, acceptance tests and
workflow states separate. A reported result is not a reproduction or owner
sign-off; none of the workflow states changed.

| Cards | Evidence-gate notes |
|---|---|
| M0 | **Unverified locally:** the release plan reports green [host CI](https://github.com/infinityengi/safefilter/actions/runs/50380925049) and [Docker CI](https://github.com/infinityengi/safefilter/actions/runs/50380925026) at `751bab5`. These are receipt links from the plan, not checks against this dirty worktree. |
| M1–M4 | **Not applicable:** the cards have no separate evidence gate; their historical agent results stand (including the M3 fixture: 117/200 unfiltered vs 0/200 filtered violations). |
| M5 | **Met as reported:** the violation target (50/50 per seed over three policies trained for 500k steps each); `seed_1` was recorded as pinned and hashed. **Unverified:** artifact identity, progress per lap vs overspeed Pure Pursuit, corner-entry clustering and absence of reversing/spinning exploits. |
| M6 | **Missed as reported:** all three marginal coverages (99.08%, 97.57%, 97.69%) exceed the written 93.5–96.5% band; joint 95.2% is not the marginal test. Wet certainty rose from 0.995514 to 0.999524 instead of dropping >40%; AUROC was 0.5728/0.2141/0.0751, below the ~0.7 warning threshold, so spread must not relax constraints. **Unverified:** source data, split provenance and the full gate; resolve the marginal vs joint target before retuning. |
| M7 | **Unverified:** the paired shock comparison, four-threshold sweep and provenance of the required Spielberg demo assets. `final` has no `L2L3`; `m8_evidence` has no `B2`. Historical shock counts were 6/30 quadrature, 5/30 nominal and 2/30 Minkowski, with adjusted McNemar p=1 for each full variant vs nominal. These counts do not establish superiority. |
| M8 | **Missed as reported:** 1/300 violations per variant, not 0 in ≥299. **Met as reported:** covariance scaling stress test (0.5×, 1×, 2×). **Unverified:** workstation full-step median <6 ms. CLAIX quadrature full-call p50/p99 were 20.66/33.22 ms, distinct from solve p50/p99 of 9.43/21.87 ms. |
| M9 | **Met as reported:** historical M12 suites ran B0–B4. **Unverified:** comparability of conditions and input limits; audit B1/B3 failures before attributing differences to tightening. B4 is a privileged oracle, not a deployable comparator. |
| M10 | **Met locally:** strict Zensical build and E1 wheel import. **Unverified:** Colab Run All and GitHub Pages deployment. The workflow permits push or manual dispatch on `main`; a local build does not verify deployment. |
| M11 | **Ran locally (simulation, 2026-12-20; see results §8):** 120/120 pairs reached the goal after pre-goal bringup retries (17 failed attempts retained). **Met:** filtered 0 D3 collisions; tick p99 3.19/3.59 ms. **Missed:** `filtered` mean rate 49.97 Hz (< 50); unfiltered showed 0 collisions (min clearance 0.032 m), so no collision contrast; delay max 83.6 ms exceeds 80 ms. The 8.31/18.95 ms watchdog values are latency **after timeout**; for `Twist` time **since last receipt** was 108.31/218.95 ms. |
| M12 | **Met as reported:** 1,690 core + 150 covariance + 2,100 robustness = 3,940 evaluations, not independent seeds, and B0 exceeded 80% violations across the three core suites. **Met locally:** release PDFs and video duration. **Missed as reported:** quadrature on Spielberg was 1/50 = 2%, not strictly <2%; Hockenheim 0/50 has a 7.11% two-sided 95% upper limit. **Unverified:** lap-time loss, hard infeasibility, individual tightening benefits, historical provenance, and owner release approval. |

Historical provenance remains **unverified**. `git cat-file -t e7905753e55075ba175d586defd13e108c472c19`
exited 128 (`fatal: git cat-file: could not get object info`).
`sha256sum uv.lock` printed `1ac3926566f4356dce69c2fd1aeec6e463a3816d070f91bab9425cb83973763f`,
not the recorded `21c9e09a177b7160e26b048349e9888e22e74e37f894f3a1d8ab6b124d91f3d1`.
The 15 manifests under local `runs/` were Gazebo pilots, not the historical
CLAIX originals. `RunManifest.capture` records source SHA, dirty flag, lock
digest, resolved config and seeds. Use the original manifests and
[Slurm sweep and merge procedure](https://github.com/infinityengi/safefilter/blob/main/slurm/README.md) to check D41–D43
revisions, policy and weight hashes, overrides, block size, seed maps, tracks,
delay and friction. Current defaults (`m8_evidence`: overspeed Pure Pursuit;
`final`: SAC, shock wet friction `dry × 0.5263157894736842`) are not proof of
historical overrides. Keep the historical tables as reported.

The Phase 3 local check found none of the reported CLAIX archive paths, original
manifests, or policy/ensemble files matching the reported hashes. The local
manifests under `runs/` are still Gazebo pilot artifacts. Historical replay and
ensemble reanalysis stop here; first transfer and verify the originals using the
historical archive recovery section of `slurm/README.md` in this checkout.
Local measurement regressions are not a replay of CLAIX failures or evidence of
passing the M6–M12 gates.

Local regression verification only, not a milestone evidence-gate run:

```bash
mkdir -p .cache/phase0
TMPDIR="$PWD/.cache/phase0" UV_OFFLINE=1 uv run pytest -q --basetemp .cache/phase0/focused tests/unit/test_summarize_runs.py::test_compare_preserves_planned_seeds_after_summarizing
# exit 0: 2 passed in 4.33s
TMPDIR="$PWD/.cache/phase0" UV_OFFLINE=1 PYTEST_ADDOPTS='--basetemp .cache/phase0/targeted' uv run pytest -q tests/unit/test_stats.py tests/unit/test_summarize_runs.py tests/unit/test_merge_blocks.py
# exit 0: 35 passed, 1 skipped in 22.93s
```

The focused test preserved missing/failed seed `43`, adverse count and
confidence bounds across both cache formats and covered a manifest-only
variant. The broader run skipped the plot test because `matplotlib` was absent
(`viz` extra, not `dev` or `bench`). The installed test dependencies sufficed;
no separate `uv sync --locked --extra dev --extra bench` was needed.

## Parallel lanes (for `/fleet` or several agent sessions)

After M1 and M2 are `agent-done`, these lanes don't touch the same files:

- **Lane A (core):** M3 → M7 → M8
- **Lane B (learning):** M4 → M5, M6
- **Lane C (baselines):** M9
- **Lane D (ROS):** M11 (only `ros2_ws/` + `docker/`)
- **Lane E (docs):** M10

## Evidence log

Write one line per evidence-gate run: date, card, command, machine, result, run directory.

Local packaging checks, **not an evidence gate**: on 2026-12-19, the dirty
working tree's wheel built as `0.1.0` and imported outside the checkout in an
isolated Python 3.11 environment. `uv run --no-sync zensical build` passed in
strict mode, and `uv run --no-sync pytest -q tests/unit/test_notebooks.py`
passed with the `viz` dependencies installed. The latter is not a Colab Run
All. The published Pages root and results URLs both returned HTTP 404; no
deployment was attempted.

Local release-plan verification, **not an evidence gate**: on 2026-12-19,
`UV_NO_SYNC=1 make verify-host` passed with 376 tests passed and 141 skipped;
`make verify` passed in the Docker reference image with 493 passed, 24 skipped
and 6 acados warnings that the terminal weighting matrix `W_e` is not positive
definite. Skips include ROS bag exports and optional RL/learning tests; see
the test output for the full list.

Local reporting work, **not an evidence gate**: lap-target runs now record
completion, termination category, finishing-step simulation time and a
normalized pre-delay intervention integral. Summaries and paired statistics
preserve explicit nonfinishes and unknown outcomes; the Pareto figure displays
completion counts. A one-step synthetic-target run verified the paired
unfiltered, nominal-filter and oracle reporting through the rendered Pareto
figure; it is not a full-length lap or performance evidence. Their interpretation
and limitations are documented in [M12](M12-final-experiments.md).

Local diagnostic pilots, **not evidence gates**: on 2026-12-19, the dirty working
tree was run in the network-isolated `safefilter:jazzy-sim` image with four CPUs
and 6 GiB memory, using `tb3_trial.launch.py`, seed 0 and a 45 s goal timeout.
The first filtered trial timed out during Nav2 startup. After changing startup
ordering, an unfiltered trial reached its goal, but a filtered trial timed out
with little movement. Its recorded odometry moved about 0.04 m versus 2.79 m
unfiltered. In an offline diagnostic using recorded inputs, a single bounding
disc for a connected obstacle cluster enclosed the robot and the solver returned
status 4. A subsequent conservative, bounded partition covers occupied cells
without dropping excess clusters; filtered and filtered-delay pilots then
reached the goal, as did an unfiltered-delay pilot. The trials used different
dirty revisions and are not matched comparative evidence. In one filtered-delay
bag, 527 `/cmd_vel_smoothed` messages averaged 50.4 Hz over their recorded
simulation-time span, with a 23.2 ms p99 inter-message gap. This is not a
measurement of filter computation time or wall-clock deadlines. A later
filtered-delay pilot recorded 143 injector receipt-to-publication delays:
40.21 ms minimum, 63.09 ms median, 79.98 ms p99 and 80.76 ms maximum; two
exceeded 80 ms. A later instrumented pilot reached the goal but revealed a
shutdown telemetry error; after a fix, another reached the goal and the node
shut down cleanly. In that last bag, 511 timer callbacks (including watchdog
ticks) had 1.89 ms median, 6.48 ms p99 and 14.16 ms maximum duration; 2 of
142 injector delays exceeded 80 ms. These are not end-to-end actuation or
deadline measurements. Contact, clearance and end-to-end timing are not
verified; large grids are
conservatively coarsened and may cause extra stopping. The MCAP bags, manifests
and logs are retained locally in the Git-ignored
`runs/local-gazebo-pilot-20261219/`; copy them separately if transferring the
project. The manifests have no source SHA because the runs used uncommitted
changes. Their `safefilter` version field reports installed distribution
metadata, which can differ from a source checkout loaded via `PYTHONPATH`;
it does not identify the executed source. New manifests also record the trial
runner's imported version and path, but these still do not prove the filter
node's source identity. The new geometry and emergency behavior still require qualified
controls review; none of these runs validates hardware safety.
The ROS node uses no uncertainty or latency tightening modules, and its delay
injector precedes the filter in filtered-delay mode. Those pilots therefore do
not validate protection against delayed filtered actuation.

An additional experimental contact-instrumented unfiltered pilot reached its
goal and recorded wheel/caster ground contacts. A separate forced-overlap test
delivered a TB3 base/obstacle contact to ROS; full-trial contact coverage and
clearance remain unverified. The earlier failed attempt, logs, bags and
forced-contact check are under `runs/local-gazebo-contact-pilot-20261219/`; see
[M11](M11-ros2-node.md) for missing-heartbeat and pre-recording limitations.

A subsequent filtered pilot with the 2 s costmap receipt watchdog reached its
goal (`runs/local-gazebo-costmap-watchdog-20261219/`). During shutdown the
filter process exited with a ROS subscription conversion error. A repeat
reached the goal and shut down cleanly, so the error is intermittent and remains
unexplained. Neither pilot is collision or comparative safety evidence.

| Date | Card | Machine | Result | Run dir |
|---|---|---|---|---|
| 2026-12-17 | M5 | CLAIX-23 (`c23ms`, `6622693`/`6622694`) | 3 seeds × 500k steps (`9.19` + `1.33` core-h); 50/50 unfiltered viol.; `seed_1` `6.217 m/s` pinned (`e0435598...`) | `$HOME/safefilter_backup/{policies,m5_eval}` / `runs/claix_m5_m6/` |
| 2026-12-17 | M6 | CLAIX-23 (`c23ms`, `6642778`) | 80 epochs (`0.33` core-h); joint Bonferroni cov. `0.952`; `weights.npz` (`d03dcfd1...`); OOD AUROC warnings logged | `$HOME/safefilter_backup/ensemble` / `runs/claix_m5_m6/ensemble/residual/` |
| 2026-12-17 | M7/M8 | CLAIX-23 (`c23ms`, `6647517` `m8_evidence`) | 300 eps × 7 variants (`31.37` core-h); all 7 variants `1/300` (`0.33%`, 95% CI `[0.01%, 1.84%]`), solve p50 `9.06–9.43 ms` | `$HOME/safefilter_backup/runs/m8_evidence_merged` / `runs/claix_batch1_summaries/m8_evidence/` |
| 2026-12-18 | M8/M12 | CLAIX-23 (`c23ms`, `6688396` `covariance_misscaling`) | D43 (`19.21` core-h): `M_full_quad` `1/50` (`2%`), `cov_double` `2/50` (`4%`), `cov_half` `2/50` (`4%`) | `$HOME/safefilter_backup/runs/final_merged/covariance_misscaling` / `runs/claix_d43_summaries/covariance_misscaling/` |
| 2026-12-18 | M9/M12 | CLAIX-23 (`c23ms`, `6688393` + `6662805`/`6665305` `spielberg`) | D43 50×13 eps: `M_full_quad` `1/50`, `M_full_mink` `1/50`, `B2` `1/50`, `B4` `0/50`, `B3` `32/50`, `B0`/`B1` `50/50` | `$HOME/safefilter_backup/runs/final_merged/spielberg` / `runs/claix_d43_summaries/spielberg/` |
| 2026-12-18 | M9/M12 | CLAIX-23 (`c23ms`, `6692167` + `6662806`/`6665306` `hockenheim`) | D43 50×13 eps: `M_full_quad` `0/50`, `B2` `0/50`, `M_full_mink` `2/50`, `B4` `0/50`, `B3` `17/50`, `B0`/`B1` `50/50` | `$HOME/safefilter_backup/runs/final_merged/hockenheim` / `runs/claix_d43_summaries/hockenheim/` |
| 2026-12-18 | M7/M9/M12 | CLAIX-23 (`c23ms`, `6688395` + `6662803`/`6665307` `shock`) | D43 30×13 eps: `M_full_quad` `6/30`, `M_full_mink` `2/30`, `B2` `5/30`, `B4` `3/30`, `B3` `21/30`, `B0`/`B1` `30/30` | `$HOME/safefilter_backup/runs/final_merged/shock` / `runs/claix_d43_summaries/shock/` |
