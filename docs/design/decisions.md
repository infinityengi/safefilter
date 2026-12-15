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
