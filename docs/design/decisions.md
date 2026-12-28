# Decision log

One line per decision. Newest at the bottom. When a decision changes the design, update
[`spec.md`](spec.md) in the same commit. "Source" says who decided: **user**, **plan**
(build plan), **guide**, **report**, **draft** (P4 section of the portfolio drafts doc), or **agent** (the agent's call, open to review).

| # | Decision | Why | Source |
|---|---|---|---|
| D1 | Licence MIT | portfolio, permissive | user |
| D2 | One monorepo (library + `ros2_ws/` + benchmarks + docs) | one CI, one version, one README | user |
| D3 | Doc precedence: build plan wins on design numbers, guide wins on milestone acceptance tests; disputed values live in spec §12 | the three docs disagree in places | user |
| D4 | Two-tier gates per milestone: **agent gate** (fast, seeded, Docker; agent may set `agent-done`) and **evidence gate** (full compute; user sets `done`) | agents can iterate quickly without over-claiming results | user |
| D5 | Milestones follow the guide's M0–M12, mapped onto build-plan Phases 1–6 (see `roadmap/STATUS.md`) | finer steps, each with an acceptance test | agent |
| D6 | acados pinned to tag `v0.6.1`; `casadi>=3.6,<=3.8.1` (matches `acados_template` requirement) | reproducible build | agent (verified) |
| D7 | Reference environment = Docker `ubuntu:24.04` + Python 3.12; host dev = uv + Python 3.11; CI covers 3.11 and 3.12 | host is Ubuntu 22.04/WSL2; acados only in Docker | agent |
| D8 | ROS 2 only in Docker (`ros:jazzy-ros-base`), never on the host | host is 22.04, Jazzy targets 24.04 | agent |
| D9 | Public API `SafetyFilter.filter(x_hat, u_plan, t_meas, P_est=None, context=None) -> FilterResult` | merges guide and report signatures; `context` carries track/obstacle data | agent |
| D10 | `FilterMode` = NOMINAL/BACKUP_TAIL/TERMINAL/STOP (0–3), matching backup tiers 0–3 | plan §8 tiers | plan |
| D11 | Extras: `learn` (torch), `rl` (gymnasium, SB3), `bench` (hydra, pandas, pyarrow), `viz`, `dev`, `docs`; core imports none of torch/gym/rclpy/SB3 (tested) | lean core, fast CI | guide + agent |
| D12 | Track data (TUMFTM, LGPL-3.0) fetched at runtime with SHA256 into `data/` (gitignored), never vendored | licence hygiene | plan + guide |
| D13 | Source PDFs/DOCX kept locally in `docs/research/source/` (gitignored); the guide is committed as markdown | no large binaries in history | agent |
| D14 | First track Spielberg; held-out Hockenheim (+ Nürburgring); Catalunya for extra ensemble data | plan §6 | plan |
| D15 | Docs site via Zensical (`mkdocs.yml`) | guide §3 | guide |
| D16 | Instruction system: lean `AGENTS.md` + spec + milestone cards + 3 skills in `.claude/skills/` (read by Copilot CLI and Claude Code); custom agents/hooks deferred to ~M4 | short, maintainable instructions | user |
| D17 | Milestone card states: `todo / in-progress / agent-done / awaiting-compute / done / blocked`; agents never set `done` | see D4 | user |
| D18 | The P4 section of *Portfolio project drafts and deep-research prompts* adds scope, deliverables and framing only; it never overrides D3 numbers or gates | it is a shorter, earlier draft | user + agent |
| D19 | One-page summary (spec §1.4) and presentation deliverables (spec §16: figures, animations, storyboard, report, slides, README, project page, Colab tutorial) follow build plan §12; the draft's extra figures are supplementary S1–S3 | one list, generated from logs | plan + draft |
| D20 | Minimum demo (hero GIF + violations-vs-interventions plot) is produced at M7, not only at M12 | an early visible result for the README | draft |
| D21 | Written-from-scratch cross-checks: CasADi vs acados (M1, 1e-4), model Jacobians vs finite differences (M2, 1e-5), own CBF-QP, own MC statistics (spec §11.5) | independent oracles catch silent bugs | draft + agent |
| D22 | Out of v1.0: CommonRoad data, MuJoCo plant, PPO as main driver; do-mpc and safe-control-gym are references only, not dependencies | scope control | draft |
| D23 | No Brev/cloud GPU for this project; W&B or MLflow optional and only mirrors the manifest | small training jobs; logs stay the source of truth | draft |
| D24 | No Mermaid. Diagrams are hand-written SVG in `docs/assets/`; interactive visuals are HTML/JS or a small React component | renders identically on GitHub, the docs site, LaTeX and slides | user |
| D25 | Independent project: no employer/internship code, data or names (EKF written from scratch) | portfolio must be publishable | draft |
| D26 | Unattended work runs through the agentkit controller (`.agentkit/`): one fresh capped Copilot session per task, `make verify` + cross-family review, then the controller commits (`commit_on_done`); workers never commit | deterministic gates and a clean per-task history; cheaper than one long chat | user + agentkit |
| D27 | No `CLAUDE.md`: `AGENTS.md` is the single instruction file for Copilot and Claude Code; Python rules live in `.claude/rules/python.md` | Copilot loaded AGENTS.md twice through `@AGENTS.md`; Claude Code reads AGENTS.md when no CLAUDE.md exists | agent |
| D28 | Credits never stop a run: `on_daily_cap: "continue"` (alert only), per-session caps are soft, per-task caps trigger a Claude Fable 5.2 redesign (max 3), then only that task blocks | long runs must not die silently on a budget; strong models only when stuck | user |
| D29 | Model ladders: cheap first (Fusion `auto` / gpt-6.2-sol), escalate to gpt-6.2-astra → Opus 5.5 → Fable 5.2; drop `auto` rungs after 2026-12-31 when the Fusion discount ends | economy with a strong fallback | user |
| D30 | Racing B2 runs on CasADi/IPOPT in M4 with the guide's low-speed terminal set | Host-runnable nominal reference; defer the acados port and the §5 steady-cornering set's 10,000-sample invariance check to M7 | user |
| D31 | The pendulum's RK4 terminal box keeps ±30° in angle and narrows the paper's angular-rate bound from ±30°/s to ±15°/s | At (29.9°, 29.1°/s), even −0.7 N m leaves the paper box after 20 ms; the smaller box is checked over 10,000 seeded 500-step rollouts under saturated LQR, not formally certified | user |
| D32 | Pendulum reproduction uses the exact nominal model rather than the learned Bayesian model, RK4 rather than forward Euler, no tightening, and the smaller terminal box from D31 | Isolate the nominal closed-loop filter check (spec §11.5); this is not a reproduction of the paper's probabilistic safety result | user |
| D33 | B1 `EcbfQp` is the textbook ECBF-QP by default; optional `braking_viability=True` adds p + v²/(2 a_max) ≤ p_max. The 500-start braking-viable-set gate applies to the option | A fixed-pole ECBF cannot keep the full braking-viable set safe (p=1.99994, v=0.01 crosses the wall); the default stays a faithful weak baseline | user |
| D34 | B0 passes through; all five smoke variants use pure pursuit (1.2 overspeed factor, friction 0.65) and 1.8 m vehicle width. B1–B4 share force bounds [−3500, 3000] N and steer bounds ±0.45 rad. B1 uses gains (4, 5) and fallback [−3500 N, 0 rad]. B2–B4 use D30's offline grid (15 × 20 ms + 15 × 60 ms), 120 s deadline/estimate age, and terminal parameters (5 m/s, 0.25 m, 0.12 rad, 0.7 friction, 0.08 1/m curvature). B3 adds a 0.5 mm/tick design disturbance, a 0.18 m clearance reference with an 85% margin cap, and 5 m/s straight-line LQR with Bryson scales (2, 0.25, 0.12, 1, 1, 0.5) and (1000, 0.2). B4 uses exact episode state and parameters, with no command delay or jitter | Reuse the M4 smoke driver and nominal limits; B1 poles (−4, −1) 1/s give fast and gentle non-oscillatory responses; B3 uses configured design assumptions, not measured error or fitted outcomes; B4 is a privileged reference. Host-only offline solver settings are not real-time claims | agent |
| D35 | Complete D30: B2 selects `terminal_kind: steady_cornering`; `low_speed` selects the original M4 box. Both racing backends enforce the same hard terminal residual at the **last node's** curvature. | At n = 0.25 m, heading = 0.10 rad, vx = 4 m/s, vy = yaw rate = 0, κ = 0.08/m, the box admits outward motion (ṅ = 4 sin(0.10)). A speed cap alone cannot make this face invariant. | user + agent |
| D36 | `safefilter:dev` includes the `bench` extra and Gymnasium; benchmark smokes needing acados run through `make bench`. | Use build-time dependencies and the container's Python rather than creating a host-mounted venv at runtime. | agent |
| D37 | The acados racing backend solves the steady-cornering terminal from outside the ellipsoid by (1) a cold-start guess from the terminal controller's closed-loop rollout and (2) a proximal term on the terminal state, anchored at the current iterate, with metric = ellipsoid Hessian and weight 3e-2. The constraint, tolerances, status codes and supervisor are unchanged. | Measured cause: the Gauss-Newton Hessian has no curvature for the thin ellipsoid, so the cheapest linearized step runs the weakly weighted lateral states (n, heading) to their box bounds and overshoots (g_end 4.8, then 45, 20, 54, ...: a 2-cycle). The proximal term has zero gradient at its anchor, so converged KKT points are those of D35; it only damps steps. | agent |
| D38 | Seed the latency covariance with `(residual_s² + sigma_jitter²) · (f fᵀ + B_c diag(Δu²) B_cᵀ)`, where `f` and `B_c` are the continuous derivative and input Jacobian at the first shifted stage and `Δu` is the difference from the last applied input. Propagate and project with `CovarianceTube` without process noise. | The state already includes median-delay compensation; only residual delay and jitter contribute to this source, independently of estimator covariance. | planner |

**D35 construction.** Progress `s` is free. At 4 m/s longitudinal speed solve the nominal
Frenet model for zero rates of `(n, heading, vx, vy, yaw rate)` at `n = 0`. Interpolate
the trim states and feedforward inputs at κ = −0.08, −0.04, 0, 0.04, 0.08/m, using
left/right symmetry. With `e = x[1:] − trim(κ)`, the residual is
`eᵀ P e / radius(κ)² − 1`. `P` and feedback `K` come from the straight trim's discrete
20 ms LQR. The radius is at most 2; ellipsoid support in lateral offset, heading and
longitudinal speed limits it further to fit the configured box. In particular a bend
consumes heading clearance, reducing both the lateral and speed excursions. The terminal
law is `u_trim(κ) − K e`, not the supervisor's emergency brake. Construction checks that
the entire input image fits the OCP bounds without clipping (D34: −3500 to 3000 N,
±0.45 rad).

**Scope of the check.** The stage preview may vary, but the tested continuation holds
the terminal curvature fixed, within ±0.08/m, with enough track clearance for the whole
ellipsoid. A change of curvature moves the trim; there is no invariance claim for
arbitrary curvature changes, a narrower future corridor, plant mismatch, or delayed
inputs. In particular this is not a recursive-feasibility proof on the nonuniform OCP
grid. The gate samples 10,000 states on and inside the five-dimensional sections, on
straight, left and right arcs, including outward normal velocity at the boundary. It
checks the unsaturated input and membership after **each** of five 20 ms NumPy RK4
steps (0.10 s). The low-speed box is retained for comparison, not claimed invariant.

**D37 measurements (M7.6c; Docker, 72 cases: v0 in {4.25, 4.5, 4.75, 5.0} m/s x proposal
{(0,0), (-1500,0), (3000,0)} x kappa {-3.7e-6, 0.04, -0.07} x margin {0, 0.03}; horizon 30,
widths 6.137/5.94; CasADi status 0 in all 72).**

| Variant | acados status 0 |
|---|---|
| before (cold start = held proposal, GN only) | 0 / 72 (all status 2) |
| terminal-controller guess only | 0 / 72 |
| proximal term only (1e-4 or 1e-2) | 16 / 72 |
| guess + proximal 1e-3 | 70 / 72 |
| guess + proximal 1e-2 | 72 / 72 |
| guess + proximal 1e-1 | 72 / 72 |
| guess + proximal 1 | 70 / 72 |

With the guess and proximal weight 1e-2, the largest per-component first-input difference
to CasADi was 9e-5 relative (below the 1e-3 agreement tolerance) and the median acados solve was
1.8 ms. The remaining two failures at 1e-3 and 1 are v0 = 5 m/s, kappa = -0.07. Rejected:
MERIT_BACKTRACKING (needs an SQP-built solver and fixed only v0 = 4.25 in the M7.6b
incident), rescaling the residual (a tangent half-space is invariant to scaling), slack
or looser tolerances (forbidden by the card). 3e-2 sits between the two passing weights.

**D37 addendum (pinned polish).** At v0 = 5 m/s, kappa = -0.07, proposal (3000 N, 0) the unpinned
solve returned steer -2.26e-5 rad where CasADi returns exactly 0: the proposal is feasible, but the
first pinned attempt starts too far from the ellipsoid to converge in one RTI step, and the
unpinned optimum carries a dual-tolerance-sized offset (qp_solver_tol_stat 1e-6). After an unpinned
success, the backend now retries the pinned solve from the converged iterate and keeps it only if it
is admissible, slack-free and terminal-feasible; otherwise the unpinned plan is restored. No
tolerance, threshold, status code or constraint changed. 72/72 agreement cases and `make verify`
(335 passed) pass.

**D39 (M8.4a).** Use `1e-6` only for the racing acados RTI equality-residual check, matching
the numerical value of the QP stationarity tolerance. At seed `134183728835869882`, step 5,
the estimated start produced a `5.09e-8 m` equality defect despite an admissible nonlinear
rollout that met the terminal constraints. The old `1e-8` cutoff rejected the iterate.
The new cutoff is over three orders of magnitude below that replay's smallest applied
margin (`1.67e-3 m`). Keep `1e-8` for the input-bound, terminal-box and steady-cornering
checks; the pinned path, correction budget and status codes are unchanged.

**D40 (M12.7).** Use an NLP iteration cap of 50 rather than the §12 trial value of 5
for racing full SQP (A6). At 5, `final_smoke` returned MAXITER on 3 of 16 steps,
starting at episode 0, step 6. Allow more iterations to meet the same convergence
criteria; do not accept MAXITER as success. The QP settings, warm start, tolerances
and RTI iteration budgets are unchanged. The larger cap is not a timing guarantee.

**D41 (CLAIX probe fixes).** Free `devel` probes (`6637407`, `6637621`) on real
`Spielberg.csv` with the frozen `seed_1` SAC driver uncovered four bugs hidden by the 8-step
synthetic-circle smoke tests: (1) `SafetyFilter._tighten` capped racing lateral margins at
`0.85 * w` instead of `0.85 * max(0, w - half_width)`, leaving negative effective corridor
widths on Spielberg bends; (2) `run_mc.py` and `EnsembleTube` used `dt_fine = 0.02` LQR
gains on `dt_coarse` stages and linearized at saturated tyre steer (`|δ| = 0.41 rad`),
producing `ρ(A+BK) = 1.13` and multi-kilometre covariance tubes, while coarse
stages (`dt > 0.02 s`) require `<= 0.02 s` sub-stepped ZOH linearization (`A_1^m`,
`Σ A_1^j B_1`) to eliminate low-speed (`v_x < 4.2 m/s`) explicit-RK4 stiffness instability
(`ρ(A+BK) <= 0.995` everywhere); (3) `AcadosRacingBackend` overwrote stage 0 of the cold-start seed with clipped `u_plan`
before unpinned RTI solves, lacked warm-to-cold fallback and a `LowSpeedTerminalSet`
cold-start rollout, and stopped cold starts after 5 RTI updates (`_eq_tol = 1e-6` from D39
is preserved, with up to 8 RTI updates on cold starts and 5 when warm); (4) `nominal_psf.yaml`
had `horizon_s = 1.20 s`, `kappa_max = 0.08` (rejecting Spielberg T3 `0.1526` and
Hockenheim `0.0943`), and `SteadyCorneringTerminalSet` (`v ≈ 4 m/s`), causing standstill
deadlocks, while `-3500 N` rear braking saturated the rear friction circle at `μ = 0.65–0.67`
and equal `[1, 1]` stage-0 weights drove induced-drag steer-braking near the hard terminal
ceiling. Switch `nominal_psf.yaml` to `low_speed` (`v_t = 6.5 m/s`, `n_max = 0.50 m`,
`heading_max = 0.35 rad`, `kappa_max = 0.16`, `u_lower[0] = -2500 N`, `u_upper[0] = 3000 N`,
`n_fine = 10`, `dt_coarse = 0.08` for `1.80 s` horizon) with `soft_speed_cap_mps = 9.2`,
three-tier weighting (corridor slack `1e4 >>` steer `[500, 10] >>` speed slack `[15, 50] >>`
force `[1, 1e-5]`), light terminal speed target (`W_e[3,3] = 2e-2`, `yref_e[3] = min(v_t, 6.0)`)
so coarse stages do not needlessly brake below `4.2 m/s`, and clipped stage-0 target in both
racing backends, keep `SteadyCorneringTerminalSet` at D35's verified `0.08/m` design, and set M6
`episode_steps = 500` with `beta = 0.5` (β-NLL) to prevent variance collapse and `43×`
calibration inflation.

**D42 (B3 acados backend and lossless C-compiled B4 oracle).** CLAIX full-sweep runs
(`6647518` `sf-shock`, `6656130` `sf-sp`) timed `B3_tube_mpc` (`CasadiRacingBackend`,
interpreted IPOPT) at ~74–91 min/episode and `B4_oracle_mpc` (uncompiled CasADi/IPOPT) at
~78–200+ min/episode, exceeding the 8 h block wall limit for 10-episode blocks. Add
`solver_backend: "casadi" | "acados_racing"` to `TubeMpc` (`configs/filter/tube_mpc_acados.yaml`,
used in `final_smoke.yaml` / `final.yaml`; `baselines_smoke.yaml` stays on `casadi` for host
CI without acados), removing the solver confound against `B2_nominal_psf` and `M_full_quad`.
Add lossless CasADi C-compilation (`compile_nlp: bool = False`, generating with
`expand=False` to produce a 2.89 MB C file and compiling `oracle_psf.c` with
`gcc -fPIC -shared -O1` in ~25 s at ~1.24 GiB peak RSS—fitting `c23ms`'s 2540 MiB/CPU
limit and delivering a ~3× IPOPT speedup while preserving identical Fiala dynamics and
IPOPT tolerances) to `OracleMpc` (`configs/filter/oracle_mpc_compiled.yaml`, used in
`final.yaml`).

**D43 (Overdamped CentrelineBrake standstill fix).** Pre-D43 CLAIX full-sweep logs
(`runs/claix_pre_d43_summaries/`) showed `8/8` Spielberg `M_full_quad`, `3/3` Hockenheim
`M_full_quad`, and `24/30` shock `M_full_quad` violations were reverse-coast drift at
`0.10–0.22 m/s` after `STOP`/`TERMINAL` bang-bang braking overshot `vx = 0` through the
`20–60 ms` `DelayFIFO` (with `0/50` real high-speed violations on both Spielberg and
Hockenheim). `CentrelineBrake.__call__` previously returned `[0, 0]` for `vx <= 0`, leaving
a zero-drag plant coasting backwards until corridor exit. Replace bang-bang cut-off with
overdamped bidirectional velocity damping (`_BRAKE_GAIN_N_PER_MPS = 5000.0`,
`_STOP_SPEED_EPS = 1e-3`): full `-brake_force_n` is unchanged for `vx >= 0.50 m/s` (at
2500 N), settles smoothly to `vx = 0` under `<= 60 ms` delay without reverse creep, and
actively brakes any `vx < 0`. `B0_no_filter`, `B1_ecbf_qp`, `B4_oracle_mpc`, and
`m8_evidence` are unaffected and retained from pre-D43 runs.

**D44 (Hard-infeasibility metric).** Count a logged step as hard-infeasible
when `solver_status` is 4 (acados QP failure) or 9 (infeasible). Count other
nonzero statuses separately. Divide by steps with recorded solver status,
not planned episodes or steps. Report missing seeds separately; if there
are no recorded statuses, leave the rate unavailable rather than zero.

**D46 (Optional steering-lag model, off by default).** The prediction model turns the
wheels instantly, but the plant has a 0.05 s lag and a 0.6 rad/s limit. With
`steer_lag_s` and `steer_rate_max` set, the racing OCP plans the wheel angle at the end
of each stage, ramps to it and limits its rate. `SafetyFilter` estimates the current
angle from its own commands and converts planned angles back to commands. No angle
sensor is assumed, and the actuator delay is not included in the estimate. With the
option off, 400 random solves were byte-identical to the previous source.

Diagnosis, not benchmark evidence: nine failing Hockenheim episodes with already-used
seeds, one corner (3,690–3,950 m), speed held equal. Departures without and with the
option were 9/9 and 0/9 at 7.5 m/s. With it, 1/9 left at 9 m/s, and 0/9 left at 7.5 m/s
for lag ×0.5 or ×2 and rate ×0.7 or ×1.5. The solver still failed on 54–70% of corner
steps at 7.5 m/s, so the option reduces departures but does not fix solver failures. Keep
it off in published configurations until it is evaluated on fresh seeds.

*Correction (2026-12-25):* the 0/9 at 7.5 m/s relied partly on those solver failures: 81% of
corner steps followed a stored plan back towards the centreline. The failures come from
the 1e-5 force-change weight, which lets iterates chatter at the 0.5 m terminal limit
until the RTI budget runs out. A trial weight of 1e-3 cut failures to 7%, but all nine cars
then crossed the edge, by at most 0.21 m (1.6–2.8 m without the option at 7.5 m/s). The
lateral margin there is about 0.03 m. The trial weight is not in the source.

*Fix (2026-12-25), still off by default:* with the option on, the force-change weight is now
1e-3, and `lateral_margin_rate` (m/s) adds a back-off that grows with look-ahead time, up to
85% of the room on each side. It starts at zero, since a margin at the current position
would itself trigger the fallback. The existing tubes shrink along the horizon (0.025 m to
0.002 m) while the measured open-loop lateral error grows (95th percentile 0.03 m at 0.02 s,
0.47 m at 1.8 s). A rate of 0.5 m/s was chosen on Spielberg and Catalunya: it covers the 99th
percentile of the shortfall, and 0.3 m/s still let one car over the edge.

One development check with parameters fixed beforehand, on Hockenheim and Nürburgring with
fresh seeds (master 3202), `M_full_quad`, five cars per track, one lap each driven in 12
separately started pieces:

| | Option off | Option on, 0.5 m/s |
|---|---|---|
| Cars that left the track or stopped for good | 7/10 | 0/10 |
| Least room to the edge | off by up to 5.4 m | 0.03 m |
| Solver failures, all steps (Hockenheim / Nürburgring) | 17.6% / 19.7% | 3.3% / 2.7% |

The departure target was met; the solver target (below 0.5% of steps) was missed. The stored
plan covered all but 5 of the 10,421 remaining failures; the terminal controller took those. Zero of 10 still allows a rate of
up to 31% (95% Clopper-Pearson). This is not benchmark evidence: published configurations
keep the option off until a full held-out run.

*Correction and cause of the remaining failures (2026-12-25), no source change:* the ten
cars above are five sampled vehicles, each driven on both tracks, with friction 0.75–1.10
(the plant draws 0.65–1.15). They are not ten independent draws: zero of five vehicles
allows a rate of up to 52%.

The remaining failures were replayed from calibration laps (Spielberg and Catalunya, master
3101). They are iterations cut short, not infeasible problems: the plan ends on the
terminal limits and force overshoots between iterations. Many last iterates miss the 1e-8
terminal tolerance by about 1e-7 m. Three trial changes, driven on the same four car-laps:

| Trial | Status 2 | Status 4 | Steps in fallback |
|---|---|---|---|
| As committed | 2.82% | 0.06% | 10.9% |
| Aim 0.1 mm inside the terminal box, dynamics residual 1e-4 | 1.42% | 0% | 7.0% |
| The same plus Levenberg–Marquardt damping 1e-3 | 0.21% | 1.63% | 6.6% |

The plan is still judged against the true terminal box. The status 4 steps with damping are
almost all one car that spun in a 10 m radius bend and stopped. A spin also occurred with
no added margin. Both cars had low friction (0.72 and 0.73), and the solver failed only once
the car was sliding. This is a separate hazard, which better convergence does not address.

**D47 (Plan for low grip, off by default).** Cars with friction near 0.65–0.75 could spin in
bends of about 10 m radius. Four causes were separated on calibration cars (master 3101):

- The prediction model assumed friction 0.95 and let braking and cornering each use all of
  it. At friction 0.65, full braking leaves the rear axle about 2,300 N of cornering force;
  the model assumed 5,400 N.
- The estimator used the same tyres and lateral velocity is not measured, so it reported
  0.2 m/s of slide when the car had 1.0 m/s.
- Solves ran out of iterations in the bend (D46), which hands over to the terminal controller.
- The terminal controller braked fully and steered fully at 7–8 m/s, which spins such a car.

Setting `planning_friction` in a racing filter config (`acados_racing`, low-speed terminal
set) gives the solver and estimator tyres with that friction and shared rear grip, and makes
`CentrelineBrake` steer within 80% of the grip and brake with what cornering leaves over. The
error tubes keep the nominal model, which their ensemble was trained around. The solver part
applies whenever the steering-lag model is on: aim 0.1 mm inside the terminal limits, accept a
dynamics residual of 1e-4, damping 1e-3. Plans are still judged on the true limits. With
default settings, 400 solves, 200 terminal actions and 200 model steps are byte-identical to
the previous source.

Same six calibration cars, three bends, friction set to 0.65, 18 drives per row:

| | Spun | Slid over 1 m/s |
|---|---|---|
| Before | 7 | 10 |
| Terminal controller only | 7 | 10 |
| Plan and solver | 2 | 10 |
| Plan, solver and estimator | 2 | 2 |
| Plan, estimator and terminal controller, no solver change | 1 | 1 |
| All four | 0 | 0 |

One validation run, fixed beforehand, with fresh cars (master 4404), `planning_friction` 0.65,
`lateral_margin_rate` 0.5, and friction set to 0.65–0.75 in the tightest bends of four tracks,
eight different vehicles per track:

| | Before | With D47 |
|---|---|---|
| Cars that spun | 6/32 | 0/32 |
| Cars that slid over 1 m/s | 15/32 | 1/32 |
| Mean speed in the bends | 8.8 m/s | 8.2 m/s |
| Iterations exhausted (status 2) | 5.4% | 10.2% |
| QP failures (status 4), mostly after a spin | 8.8% | 0.7% |

Zero of 32 allows a rate of up to 11% (95% Clopper-Pearson). The Catalunya and Spielberg bends
were also used for tuning, with other cars.

**The whole-lap part of the same validation missed its target (no spin, stop or departure).**
Six more fresh
cars, friction as drawn (0.67–1.15), one lap each in 12 pieces on Hockenheim or Nürburgring:
before, two cars spun and stopped for good; with D47 none spun, but one left the track by
0.63 m and stopped. Status 2 rose from 2.9% to 7.2% of steps. The departure was not a spin: ensemble
certainty fell to 0.345 for one step, below the 0.35 threshold, and STOP brakes without
steering, so the car went straight on in a bend and never recovered. Both the threshold and
the zero-steer STOP predate this change; STOP also occurred in 3 of 64 bend drives before it
and 1 of 64 with it. This is a separate open hazard. Solver failures rose and remain far above
the 0.5% target: the low-grip problem is harder to converge. This is simulation evidence, not benchmark evidence: published
configurations keep the option off.

**D48 (Steer in STOP while the estimate is good, on with `planning_friction`).** STOP brakes
without steering because its first causes are a stale or invalid estimate, where steering
would be blind. It is also entered on low ensemble certainty, when the estimate is fine. In
a bend the car then went straight on, the solver failed, and STOP never ended; this caused
the D47 whole-lap departure.

With `steer_in_stop`, STOP uses the terminal controller whenever the current estimate is
fresh and valid, and is unchanged otherwise. `run_mc` sets it with `planning_friction`, whose
grip limit makes steering while braking safe. The certainty threshold and the one-step trigger
are unchanged: steering was enough, so the check was not weakened. Published configurations
keep the straight STOP and therefore this hazard.

Calibration (master 3101, three cars, three bends, friction 0.65 and 1.0) with certainty
forced low in each bend for one step or 0.5 s: 29 of 36 drives left the track or stopped for
good with the straight STOP, 0 of 36 with steering.

One validation, fixed beforehand, with fresh cars (master 5505) and friction as drawn:

| | Before | With D48 |
|---|---|---|
| Forced one-step dips in bends, cars that left the track or stopped for good | 16/16 | 0/16 |
| Whole laps without forced dips, cars that spun, left the track or stopped | not run | 0/6 |

STOP lasted at most 0.8 s in the forced cases. It did not occur in the six whole laps, so those
check for regressions rather than for this fix; the D47 failure itself, rerun, stays on the
track. Zero of 16 allows a rate of up to 21%, zero of 6 up to 46% (95% Clopper-Pearson).
Status 2 is still 7.0% of steps against a 0.5% target. Simulation only, not benchmark evidence.

**D49 (Fewer solver failures, an edge margin, and feedback while sliding; on with the steering
lag).** All of it is active only with `steer_lag_s` and `steer_rate_max`. It replaces the solver
settings of D47 (aim 0.1 mm inside the terminal limits, residual 1e-4, damping 1e-3).

1. *Solver.* Plans often end in a corner of the terminal limits, where iterates kept landing
   just outside. The solver now aims 1 cm inside, accepts a residual of 1e-2 and uses damping
   0.1. Accepted plans are still full rollouts checked against the true limits.
2. *Edge margin.* With fewer failures the driver could hold the car close to the edge.
   `lateral_margin_m` (0.6 m unless set) is a fixed back-off from both edges.
3. *Slip limit.* `rear_slip_max` (0.1 rad unless set) limits planned rear-axle slip, or allows
   the present slip if that is larger. The terminal set ignores sideways speed, so plans could
   slide and still pass.
4. *Replay clock.* BACKUP_TAIL plays one stage per 0.02 s control step, although stages after
   the tenth last 0.08 s, so the end of a plan ran four times too fast. With the steering lag a
   stored plan is now played on its own clock.
5. *Feedback while sliding.* While the estimated rear slip exceeds the limit, the terminal
   controller drives (TERMINAL), even if a solve succeeds, and does not brake.

Items 1 to 3 alone failed their validation (master 6606): 1 of 56 low-grip bend drives spun,
against 0 of 56 at D48. Solves fail once the car slides; an old plan was then replayed for about
0.6 s without feedback, and TERMINAL braked in mid-slide. In a playback with the exact vehicle
the terminal controller saved that car if it took over early or did not brake. Correcting only
the clock was worse (3 of 6 trial drives spun). Feedback only after failed solves was not
enough either: a plan may slip as much as the car already does, so the driver's full throttle
passed through. Hence items 4 and 5 together.

One validation of all five, fixed beforehand, with fresh cars (master 7707),
`planning_friction` 0.65 and `lateral_margin_rate` 0.5:

| | D48 | With D49 |
|---|---|---|
| Low-grip bends (0.65): spun, left the track or stopped for good | 0/56 | 0/56 |
| Same, more cars | not run | 0/56 |
| Low-grip bends: over 1 m/s sideways | 7/56 | 0/56 (0/56 more cars) |
| Whole-lap drives: spun, left the track or stopped for good | 0/72 | 0/72 |
| Whole-lap drives: over 1 m/s sideways | 0/72 | 1/72 |
| Forced certainty dips in bends: bad drives | not run | 0/16 |
| Closest to the edge, bends / laps | 0.78 / 0.10 m | 0.68 / 0.68 m |
| Mean speed, bends / laps | 8.77 / 9.00 m/s | 8.26 / 8.64 m/s |
| Iterations exhausted (status 2), bends / laps | 10.87% / 6.69% | 2.64% / 0.84% |

It passed. The one lap drive reached 1.05 m/s in a tight turn at 5.7 m/s with rear slip about
0.05, so the tyres were not sliding. Zero of 112 allows a rate of up to 3.2%, zero of 72 up to
5.0% (95% Clopper-Pearson), so a rare spin is not excluded. The cost is 4 to 6% of mean speed.
Status 2 still misses the 0.5% target.

Without the steering lag nothing changes, so published configurations keep the fast replay
clock of item 4. The warm start and the plan shift also count by stage; they only affect
the solver's starting guess and are unchanged. Simulation only, not benchmark evidence.

*Large safety test (2026-12-27), passed.* D49 (`46b07f2`) against D48 (`f1c8eb7`), both with the
steering lag, `planning_friction` 0.65 and `lateral_margin_rate` 0.5. Master seed 8808, 1,000
different cars, one run on one PC, pass rule fixed beforehand. The tracks were the four already used
plus Budapest, Oschersleben, Silverstone and Zandvoort, which neither version had driven. A drive is
bad if the car leaves the track, turns more than 1.2 rad from it, or is stopped at the end.

| Rule | Result |
|---|---|
| At most 3 of 1,000 D49 drives bad | 0 (rate up to 0.37%, 95% Clopper-Pearson) |
| No more bad drives than D48 on the 896 shared drives | 0 against 3 |

| | Bends, D48 | Bends, D49 | Laps, D48 | Laps, D49 | Forced dips, D49 |
|---|---|---|---|---|---|
| Bad drives | 3/512 | 0/512 | 0/384 | 0/384 | 0/104 |
| Over 1 m/s sideways | 44 | 0 | 0 | 3 | 7 |
| Closer than 0.5 m to the edge | 41 | 1 | 62 | 0 | 0 |
| Closest to the edge | 0.10 m | 0.42 m | 0.09 m | 0.62 m | 0.60 m |
| Iterations exhausted (status 2) | 9.98% | 2.20% | 6.09% | 0.83% | 2.46% |
| Mean speed | 8.71 m/s | 8.26 m/s | 8.99 m/s | 8.66 m/s | 8.01 m/s |
| Filter steps over 20 ms | 5.4% | 4.0% | 3.7% | 2.1% | 4.5% |

Bends used friction 0.65; laps and dips used friction as drawn (0.65-1.15). Laps were driven in 12
separately started pieces. The three bad D48 drives slid in low-grip bends and got stuck; one also spun.

Limits: 0 against 3 does not show fewer bad drives than D48 (exact McNemar p = 0.25). Drives in one
bend are alike, so the bound describes these bends and tracks, not all roads. Friction below 0.65
was not tested. The deadline was not enforced (`deadline_s` was 10 s), so late steps were still used
and real-time operation is not shown. Status 2 still misses the 0.5% target. Published configurations
are unchanged, and so are their results, including 91/100 on Hockenheim. Simulation only, not benchmark
evidence. Do not retune on master 8808.

**D50 (The racing solver stops before the deadline).** Racing runs set `deadline_s` to 10 s or more,
so late steps were used as if on time. In the D49 safety test 3.7% of steps took over 18 ms, and every
solve that ran out of iterations did. A deadline alone rejects a late result, but only after the solver
has finished; on a car that solve would also hold up the next step.

`SafetyFilter` now gives the solver the time the step must end (`stop_at`), if the solver has that
attribute. `AcadosRacingBackend` gives up with status 7 before an iteration that would probably end
later, judged by the longest one so far in the same solve. The backup then acts in the same step. A
single iteration cannot be interrupted, so rare overruns remain. With deadlines that are never reached,
as in the published racing configurations, nothing changes.

Trial with already-used calibration cars (master 3101), the same 64 drives per row (32 low-grip bends,
24 lap pieces, 8 forced dips), lag, `planning_friction` 0.65, `lateral_margin_rate` 0.5, two drives at a
time on one PC:

| | Bad drives | Closest to the edge | Mean speed | Steps in fallback | Steps over 20 ms | p99 |
|---|---|---|---|---|---|---|
| No deadline | 0 | 0.42 m | 8.41 m/s | 7.0% | 3.21% | 25.6 ms |
| 18 ms, late results rejected | 0 | 0.42 m | 8.46 m/s | 10.2% | 2.72% | 24.1 ms |
| 18 ms, solver stops itself | 0 | 0.42 m | 8.47 m/s | 10.4% | 0.11% | 17.8 ms |

Zero of 64 allows a rate of up to 5.6% (95% Clopper-Pearson). This is calibration, not validation.
Step times are for the filter call on a desktop PC without a real-time kernel; the driver policy and
the estimator update are not included. The simulated car still receives each command on time, so a
remaining overrun is counted but does not delay the car.

Validation on new cars (master 9909, 2026-12-27), code `5cb95ed`, 18 ms deadline, otherwise the options
above. The rule was fixed before the run: at most 3 of 1,000 drives bad and at most 0.5% of all steps
over 20 ms. Both parts passed. Each drive used a different car; every drive gave a result, without reruns.

| | Bad drives | Closest to the edge | Mean speed | Steps in fallback | Steps over 20 ms | p99 | Longest step |
|---|---|---|---|---|---|---|---|
| Low-grip bends | 0/512 | 0.41 m | 8.34 m/s | 12.2% | 0.37% | 18.2 ms | 68 ms |
| Lap pieces | 0/384 | 0.50 m | 8.69 m/s | 8.3% | 0.33% | 17.9 ms | 80 ms |
| Forced dips | 0/104 | 0.45 m | 8.10 m/s | 11.4% | 0.18% | 17.9 ms | 74 ms |
| All | 0/1,000 | 0.41 m | 8.45 m/s | 10.2% | 0.33% | 18.0 ms | 80 ms |

Zero of 1,000 allows a rate of up to 0.37% (95% Clopper-Pearson). In 8 drives the car slid sideways at
more than 1 m/s without leaving the track, spinning or getting stuck. The solver stopped itself in 3.7% of steps, and 1.0% of steps took over
18 ms. There was no arm without the deadline on these cars, so this does not measure what the deadline
costs. The longest step, 80 ms, is four control periods: this is not a hard real-time guarantee, and the
cause of the longest steps was not traced. The limits on step times stated for the trial apply here too.
Do not retune on master 9909.

### D45 (proposed, owner decides): M6 coverage target

The historical M6 results missed the 93.5–96.5% per-dimension gate:
coverage was 99.08% for longitudinal velocity, 97.57% for lateral
velocity, and 97.69% for yaw rate. Historical joint Bonferroni coverage
was 95.2%, within the corresponding joint target band. The original
splits are unavailable locally, so independence remains unverified;
wet-surface certainty also rose. Joint calibration does not establish
that every dimension is well calibrated or that the OOD gate passed.

- **Retain the per-dimension gate.** Record the miss, preserve the original
  acceptance criterion, and require fresh held-out evidence before sign-off.
- **Adopt a joint gate for future runs.** Predeclare it for the vector
  prediction target and keep reporting every marginal and the wet/OOD
  diagnostics; do not retrospectively turn the marginal miss into a pass.

No retuning or acceptance change is made here. Owner item O6 decides which
gate future M6 evidence must meet.
