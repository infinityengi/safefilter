# safefilter — design specification

> **Single source of truth.** This document consolidates the three research documents in
> `docs/research/` (the build plan, the research report, the research guide). When they
> disagree: **the build plan wins on design numbers, the guide wins on milestone
> acceptance tests**, and every disputed value is listed in [§12 Tunable defaults](#12-tunable-defaults-disputed-values)
> with its source and alternatives. Decisions taken after the documents were written are
> logged in [`decisions.md`](decisions.md). If you change a design choice, update this file
> and add a line to `decisions.md` in the same commit.
>
> Everything marked *(estimate)* is a starting point to tune or measure, never a result.

## 1. What and why

**safefilter** is an MIT-licensed, pip-installable Python library (compiled C solver kernels
via acados) that wraps any learned or scripted planner and **minimally modifies its proposed
input** so that hard state and input constraints hold despite three physical uncertainty
sources:

1. **model mismatch**, captured by a calibrated probabilistic ensemble on a physics residual,
   with a UPSi-style certainty gate;
2. **loop latency** (compute + actuation delay and jitter);
3. **state-estimation error** (EKF / AMCL covariance).

It is a portfolio / interview project: the engineering must look production-grade, every
number must be reproducible from a seed and a config, and claims must stay inside what the
evidence supports (§1.2).

### 1.1 Deliverables

| Demo | Content | Role |
|---|---|---|
| **Demo 1 — racing** | Dynamic single-track car on TUMFTM **Spielberg** (held-out: **Hockenheim**), driven by an aggressive SB3 **SAC** policy; unfiltered vs nominal PSF vs tightened PSF (+ baselines, ablations) under randomised friction, mass, latency and noise | Main quantitative result |
| **Demo 2 — ROS 2** | `safefilter_node` (ROS 2 **Jazzy**) between Nav2's velocity smoother and the Collision Monitor, TurtleBot3 in Gazebo Harmonic, injected latency and degraded localisation | Proves real-time ROS 2 integration |
| Artefacts | Results table from logs, 7 figures, ≤ 90 s video, README GIF, docs site, v1.0.0 release, 6-page technical report | Portfolio |

### 1.2 Claims policy (what we may say)

| Stage | Method | Allowed claim |
|---|---|---|
| Nominal PSF | exact model, invariant terminal set | recursive feasibility ⇒ constraint satisfaction (theorem, Wabersich & Zeilinger 2021) |
| L0 | constant margin per constraint | empirical only |
| L1 | geometric ε_i schedule | safety w.p. ≥ p_S *if* the paper's assumptions and error bound hold |
| L2 | covariance tube frozen along previous solution | chance-constraint *approximation* (Gaussian, linearised); not a guarantee |
| L3 | certainty gate tr(G)/n ≥ ξ | avoids model exploitation; empirical |
| L4 (stretch) | UPSi rigorous ellipsoidal tubes or acados zoRO | formal only under Lipschitz + consistency assumptions |

Rules: SQP-RTI adds no guarantee of its own (always check residuals). The ensemble's spread is
used as a **gate**, not as a calibrated probability, unless coverage tests show otherwise.
Demos are "**safe in simulation under stated assumptions**", never "certified safe".
Headline violation rates need enough episodes: 0 violations in **299** episodes ⇒ < 1 %
at 95 % confidence; **2,995** ⇒ < 0.1 % (Clopper–Pearson).

### 1.3 Non-goals (v1.0)

Hardware deployment; multi-agent collision avoidance; neural networks inside the OCP;
a C++ core (acados is already compiled C — revisit only if measured p99 misses the
deadline); proprietary data, code or hardware from any employer.

Also out of v1.0 (optional extensions only after M12): CommonRoad scenarios as an extra data
source, a MuJoCo car as an alternative plant, PPO as the main unsafe driver (SAC is the
default; PPO is allowed only as an extra planner), and do-mpc / safe-control-gym as
dependencies. Those two are **references only**: compare against them, don't import them.

### 1.4 One-page summary

| | |
|---|---|
| **Goal** | Minimally modify any planner's input so hard constraints hold under model mismatch, latency and estimation error, in real time (acados, 50–100 Hz) |
| **Minimum demo** | GIF of the aggressive SAC car leaving Spielberg unfiltered and held on track with the filter, plus a violations-vs-interventions plot (first produced at M7; see §16) |
| **Metrics** | violation rate (Clopper–Pearson CI), intervention rate/magnitude, lap-time loss vs oracle, solve time p50/p99, infeasibility rate, ensemble coverage (§11.3) |
| **Baselines** | no filter, exponential CBF-QP, nominal PSF, constant-margin tube MPC, oracle MPC (§11.1) |
| **Unsafe planners** | SB3 SAC (main); scripted aggressive planner = overspeed Pure Pursuit (M4/M5) |
| **Out of scope** | §1.3 |

## 2. The filter problem

At each control step with planner proposal `u_plan` and estimate `(x̂, P, t_meas)`:

```text
min_{u_0..u_{N-1}, ξ ≥ 0}   ‖u_0 − u_plan‖²_R  +  Σ_i ‖u_{i+1} − u_i‖²_{R_Δ}  +  ε_x Σ_i ‖x_i‖²  +  w₁·1ᵀξ + w₂·‖ξ‖²
s.t.  x_0 = x̂ predicted forward from t_meas over the delay bound τ̂ (input buffer replay)
      x_{i+1} = F_RK4(x_i, u_i; Δt_i)                      (non-uniform grid Δt_i)
      h_j(x_i, u_i) ≤ −m_{i,j} + ξ_{i,j}                    (track, heading, friction ellipse, inputs)
      c(x_i, u_i) ≥ ξ_cert − ξ_c,i                          (certainty, soft, heavy penalty; optional)
      x_N ∈ S_t                                             (terminal safe set, hard)
```

Apply `u_safe = u*_0` if the solve is trusted (§8), otherwise the backup. When `u_plan`
admits a safe continuation the filter returns it unchanged (pass-through within 1e-6
for the toy systems; `passthrough_tol` in `FilterConfig`).

- Rate term `R_Δ` suppresses chattering (multi-step PSF literature); state regulariser
  `ε_x` keeps the Gauss–Newton Hessian positive definite.
- Exact-penalty slacks keep the QP feasible when uncertainty jumps; slacks must be
  identically zero when the hard problem is feasible (choose `w₁` above the dual bound).
- Margins `m_{i,j} ≥ 0` come from the tightening engine (§7) and enter acados as
  **per-stage parameters / bounds** (`lh`, `uh`, `lbx`, `ubx`, `p`); the OCP structure is fixed
  and code-generated once.

## 3. Architecture

```text
planner ──u_plan──┐      estimator ──x̂, P, t_meas──┐
                  │      (optional caller-side delay compensation)
                  ▼                                ▼
┌────────────────────────── SafetyFilter.filter ───────────────────────────┐
│ 0. Input checks: NaN or stale estimate → skip solve, go to supervisor     │
│ 1. Optional ensemble on shifted plan → residual spread and certainty     │
│ 2. Optional tightening modules → per-stage margins m[i, j]               │
│ 3. SolverBackend (acados SQP-RTI + HPIPM): update p/bounds, solve          │
│ 4. BackupSupervisor → NOMINAL | BACKUP_TAIL | TERMINAL | STOP             │
│    TERMINAL: backup(x); STOP: backup.emergency_stop(x)                    │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   ▼ FilterResult
             u_safe → simulator or ROS 2 node: nominal PSF (no tightening)
             caller (benchmarks) logs StepRecord → Parquet
```

For invalid or stale input, `BackupSupervisor.update(estimate_stale=…,
nan_detected=…)` selects STOP without solving. Recovery requires
`recover_after_k_solves` consecutive good solves. The supervisor checks the
full filter-call deadline from entry to the supervision decision, including
tightening and solve. The reported `solve_time_s` remains solve-only. For the racing
and differential-drive controllers, STOP uses straight braking or zero
Twist, respectively, instead of TERMINAL feedback (see §8; D48 adds an option).

The ROS 2 node uses the nominal PSF without ensemble, latency, or estimator
tightening. The benchmark caller, not the filter, writes the `StepRecord`.

The same flow as a figure, [`docs/assets/architecture.svg`](../assets/architecture.svg)
(hand-written SVG; reuse it in the README, the report and the slides):

![safefilter architecture](../assets/architecture.svg)

### 3.1 Public API (target; stubs exist in `src/safefilter/`)

```python
from safefilter import SafetyFilter, FilterConfig

sf = SafetyFilter(
    model,
    solver,
    backup,
    tightening=[EnsembleTube(...), LatencyMargin(...), EstimatorCovariance(...)],
    config=FilterConfig(),
)
sf.reset(x0)
r = sf.filter(x_hat, u_plan, t_meas, P_est=None, context=None)
# r.u_safe, r.mode, r.reason, r.intervened, r.intervention_norm, r.solver_status,
# r.solve_time_s, r.total_time_s, r.min_certainty, r.predicted_states, r.margins
```

Types and Protocols (`DynamicsModel`, `TighteningModule`, `SolverBackend`,
`BackupController`, `FilterResult`, `FilterMode`, `ReasonCode`) live in
`safefilter/types.py`. Components are composed by constructor injection; there are no
global registries.

### 3.2 Module map

| Package | Contents | Milestone |
|---|---|---|
| `models/` | double integrator, pendulum, kinematic + dynamic single-track (linear / Pacejka tyres, low-speed blend), differential drive; `track.py` TUMFTM loader + C² spline + Frenet | M1–M3, M11 |
| `constraints/` | box / half-space with gradients, track corridor, terminal sets + sampled invariance check | M1–M3 |
| `solvers/` | `acados_backend.py` (production), `casadi_backend.py` (IPOPT reference, CI without acados) | M1 |
| `backup/` | supervisor state machine, stored-plan replay, centreline brake, e-stop | M1, M3 |
| `estimation/` | EKF (racing), delay buffer + latency quantile tracker | M2, M8 |
| `uncertainty/` | NumPy ensemble inference, UPSi certainty, conformal / isotonic calibration | M6–M7 |
| `tightening/` | L0/L1 schedules, covariance propagation (L2), latency + estimator margins, combination | M7–M8 |
| `baselines/` | exponential CBF-QP, constant-margin tube MPC | M9 |
| `wrappers/` | `SafeGymWrapper` (gymnasium imported lazily) | M4–M5 |
| `learn/` | ensemble training (**only place torch is imported**) | M6 |
| `sim/` (add in M2) | racing plant (Fiala + load transfer + steering lag + FIFO delay, 500 Hz RK4), sensors | M2 |
| `benchmarks/` (repo root) | `fetch_tracks.py`, `train_sac.py`, `train_ensemble.py`, `run_mc.py`, `make_figures.py` | M2, M4–M6, M12 |
| `ros2_ws/src/safefilter_ros/` | ament_python node, delay injector, costmap → obstacles, launch, params | M11 |

### 3.3 Timing budget (per step, estimates to be measured)

| Stage | 100 Hz workstation budget |
|---|---|
| delay compensation | 0.2–0.4 ms |
| ensemble inference along horizon (NumPy, stacked weights, 1 thread) | 0.3–1.0 ms (target < 1.2 ms) |
| tightening | 0.3–0.6 ms |
| acados SQP-RTI step | 1–4 ms (p99 cap 7.5 ms) |
| backup + logging | < 0.5 ms |
| **Targets** | **solve p50 < 4 ms, p99 < 10 ms (workstation); 50 Hz on laptop** |

Preallocate solver, buffers and ensemble weights; no allocation, no torch, no Python loops
over ensemble members in the control loop. Log acados `time_tot` every step.

## 4. Models

### 4.1 Plant vs prediction model (deliberate mismatch)

| | Prediction model (inside OCP) | Simulated plant (ground truth) |
|---|---|---|
| Tyres | Pacejka (CasADi) | **Fiala brush, combined slip, longitudinal load transfer** |
| Steering | ideal; optional lag and rate limit (D46) | first-order lag 0.05 s + 0.6 rad/s rate limit |
| Integration | RK4, acados ERK (4 stages, 2 steps) | RK4 at **500 Hz** (10 sub-steps per 50 Hz tick) |
| Low speed | kinematic blend | logistic blend to kinematic below **1.2 m/s** |
| Delay | compensated by buffer replay | FIFO command buffer + jitter |

Build order (guide): kinematic → dynamic with linear tyres → Pacejka → Fiala plant.

```text
Kinematic:  x=[X,Y,ψ,v], u=[a,δ];  β=atan(l_r tanδ/(l_f+l_r)); Ẋ=v cos(ψ+β); Ẏ=v sin(ψ+β); ψ̇=v sinβ/l_r; v̇=a
Dynamic:    x=[X,Y,φ,v_x,v_y,ω], u=[d,δ]
            v̇_x=(F_rx − F_fy sinδ + m v_y ω)/m ;  v̇_y=(F_ry + F_fy cosδ − m v_x ω)/m ;  ω̇=(F_fy l_f cosδ − F_ry l_r)/I_z
            α_f = δ − atan((ω l_f + v_y)/v_x) ;  α_r = atan((ω l_r − v_y)/v_x)
Pacejka:    F_y = D sin(C atan(B α))    (linear baseline: F_y = B C D α)
Steer lag:  δ̇_a = K_δ (δ_cmd − δ_a)
Frenet:     ṡ=(v_x cosμ − v_y sinμ)/(1 − nκ);  ṅ = v_x sinμ + v_y cosμ;  −w_r(s)+b/2 ≤ n ≤ w_l(s)−b/2
Diff drive: Ẋ=v cosθ, Ẏ=v sinθ, θ̇=ω, v̇=(v_cmd−v)/τ_v, ω̇=(ω_cmd−ω)/τ_ω;  |v ± ω b/2| ≤ v_w,max
```

### 4.2 Vehicle parameters (build plan; estimates)

| Parameter | Nominal (OCP) | Plant randomisation |
|---|---|---|
| mass m | 1,250 kg | ±15 % |
| yaw inertia I_z | 1,850 kg·m² | ±15 % |
| l_f / l_r | 1.25 / 1.45 m | fixed (±0.05 m CoG shift in stress tests) |
| CoG height | 0 (neglected) | 0.50 m (load transfer) |
| friction μ | 0.95 | U[0.65, 1.15] per episode; 0.50 wet patch (OOD) |
| cornering stiffness C_f / C_r | 65,000 / 72,000 N/rad | ±20 % |

### 4.3 Sensing, latency (build plan; estimates)

- EKF at 50 Hz on GNSS-like pose: position σ 0.05–0.25 m (tunnel: 0.60 m for 2 s), heading
  0.015 rad, speed 0.10 m/s, yaw-rate gyro 0.02 rad/s; v_y unmeasured.
- Delay: discrete {0, 20, 40, 60} ms + uniform jitter 0–8 ms.
- Track data: TUMFTM racetrack-database (LGPL-3.0), **fetched at runtime** with SHA256 check
  into `data/tracks/`; never committed. Spielberg (train), Catalunya (extra ensemble data),
  Hockenheim + Nürburgring (held-out).

## 5. Constraints and terminal sets

- Demo 1 stage constraints: tightened track corridor in Frenet `n`; heading alignment `|μ|`;
  friction ellipse `(F_x/μF_z)² + (F_y/μF_z)² ≤ 1`; input box `|δ| ≤ δ_max`, `d ∈ [d_min, d_max]`;
  optional certainty constraint.
- **Terminal set, Demo 1 (build plan):** a moving centreline-aligned steady-cornering
  corridor (small `n`, small `μ`, `v ≤ v_t` with `v_t ≤ √(μ_min g / κ_max)` over the
  braking-distance window), invariant under a terminal LQR/Stanley centring controller;
  **verified by sampling 10,000 terminal states**. Fallback if invariance fails: lower
  `v_t` by 15 % and extend the coarse horizon to 1.8 s; last resort is the guide's low-speed
  set.
- **Terminal set, toys and Demo 2:** standstill (`v = 0`) inside the constraints.
- Horizon must cover braking: `Σ Δt_i ≥ (v_max − v_t)/a_brake` — check this in a test.

## 6. Uncertainty model (residual probabilistic ensemble)

| Item | Decision |
|---|---|
| What it learns | residual of the **velocity states** `(v_x, v_y, ω)` vs the Pacejka prior; inputs `(v_x, v_y, ω, d, δ)` (5D → 3D) |
| Members | E = 5, independent seeds, full data + independent shuffling (no bootstrap) |
| Network | 2 × 64 SiLU, outputs mean + log-variance; PETS soft-clamped log-variance |
| Loss | heteroscedastic Gaussian NLL (β-NLL with β = 0.5 as ablation) + weight decay; AdamW lr 1e-3, cosine, batch 256, 80 epochs |
| Data | 60k–90k train transitions (50 % nominal laps 5–28 m/s, 30 % chirp/sinusoidal excitation, 20 % randomised friction) + 15k–22.5k disjoint calibration transitions; split **by episode** |
| OOD sets | Hockenheim, Nürburgring, μ = 0.50 wet patch — never used for training or calibration |
| Calibration | split conformal per-dimension scale (Bonferroni over 3 dims); isotonic as benchmark; store in checkpoint |
| Runtime | export stacked weights to `.npz`; NumPy batched matmul over all horizon nodes; 1 thread |
| UPSi decomposition | aleatoric Σ̄ by inverse-variance (precision) averaging; epistemic Σ̂ from member disagreement; `G = Σ̄(Σ̄ + Σ̂)⁻¹`; certainty `c = tr(G)/n` |
| Acceptance | 95 % coverage within 93.5–96.5 % on held-out; certainty drops > 40 % on the wet patch; OOD AUROC reported — **if AUROC < ~0.7 (estimate), do not use the spread to relax constraints** |

Train the residual on **ground-truth simulator states**, otherwise Σ̄ absorbs measurement noise.

## 7. Constraint tightening

Along the shifted previous plan, linearise `A_i, B_i`, take a speed-indexed LQR gain `K_i`,
form `A_cl,i = A_i + B_i K_i`, and propagate three separately switchable covariance tracks:

| Source | Switch | Initialisation / injection |
|---|---|---|
| (c) estimator | `use_estimation_tightening` | `Σ_0 = P_EKF` predicted over τ̂; `Σ_{i+1} = A_cl Σ_i A_clᵀ` |
| (b) latency | `use_latency_tightening` | open-loop growth over residual delay `Δτ = τ_upper − τ̂` and jitter; state is already predicted over τ̂, so **only the residual** gets a margin |
| (a) ensemble | `use_ensemble_tightening` | inject calibrated aleatoric `Σ̄_i` each stage; epistemic `Σ̂` **only drives the certainty gate** (no double counting) |

Per-stage margin for constraint `j` with gradient `h_j`:
`m_{i,j} = Φ⁻¹(p) · √(h_jᵀ Σ_i h_j)` for half-spaces; `r − √(χ²₂(p) λ_max)` for 2-D
distances. Combine sources by **quadrature** (default, independent errors) or **Minkowski**
(sum, conservative). Tighten inputs by `K` so ancillary corrections don't saturate.
Cap the lateral margin at 85 % of half-width (deadlock guard).

Rollout stages (each a separate result): L0 constant → L1 geometric ε_i
(`ε_i = ε(1−√ρ^i)/(1−√ρ)`, start ρ ≈ 1, ε ≈ 1/N) → L2 covariance tube → L3 certainty gate →
L4 stretch. Latency: use a **local** delay bound (adaptive), never one large worst-case
delay (Kalaria: a fixed 0.2 s worst-case delay made the controller too slow to react).

Recursive feasibility holds only for the nominal filter with exact model and invariant
terminal set; with (a) it needs the certainty gate to bound growth, with (b) it needs the
actual delay ≤ τ_upper, with (c) it needs stationary P (GNSS outage ⇒ corridor collapse ⇒
TERMINAL before it collapses).

## 8. Backup supervisor

| Mode (tier) | Entered when | Action |
|---|---|---|
| NOMINAL (0) | solve status 0, slacks < tol, residual < tol, within deadline | apply `u*_0`, shift warm start |
| BACKUP_TAIL (1) | status ≠ 0, deadline exceeded, residual or slack too large | replay the next stored input (shrinking horizon), one stage per control step or, with the steering lag, on the plan's own clock (D49); re-solve next tick |
| TERMINAL (2) | stored plan exhausted, slack > 0.15 m, or (steering lag only) estimated rear slip over its limit (D49) | centreline LQR brake with friction-limited deceleration (diff drive: brake to stop); no braking while the rear slips over the limit (D49) |
| STOP (3) | nonfinite inputs or solver diagnostics, status 1, estimate older than limit, certainty < ξ_min for M steps | straight steering with bounded racing brake force; zero Twist for differential drive |

Return to NOMINAL only after **K consecutive successful solves** (`recover_after_k_solves`).
STOP keeps its emergency command during those recovery ticks. Racing reuses the
standstill damping from D43 without the terminal controller's centreline steering,
unless `steer_in_stop` is set and the current estimate is fresh and valid (D48).
It can use the last trusted estimate for one emergency command if the current
estimate is invalid or stale. Before a trusted estimate or during continued
estimate loss it commands zero force and zero steering rather than hold a signed
force after the car may have changed direction. This does not guarantee a
physical stop without a usable estimate. The ROS freshness watchdog is separate:
it publishes zero Twist and requests a filter reset; a filter STOP by itself
does not reset recovery history.

`BACKUP_TAIL` replays stored inputs; no feedback term is implemented. Without the steering
lag, stages of 0.08 s are replayed in 0.02 s steps, four times too fast (D49).

Callers can record transitions using `ReasonCode`. acados v0.6.1 status codes (verified): 0 success,
1 NaN detected, 2 max iter, 3 min step, 4 QP failure, 5 ready (not solved), 6 unbounded,
7 timeout, 8 QP scaling bounds not satisfied, 9 infeasible. Mapping: skill `acados-ocp`.

## 9. Unsafe RL driver (Demo 1)

- SB3 **SAC**, MLP [256, 256], lr 3e-4, buffer 300k, batch 256, auto-entropy.
- Observation (24-D): `(v_x, v_y, ω, n, μ, δ_prev, d_prev, …)` + 8 look-ahead curvatures +
  8 look-ahead widths every 5 m (40 m preview).
- Action `(d, δ) ∈ [−1, 1]²`. Reward: progress − small action-change penalty − small
  off-track penalty (0.2); **do not terminate on mild excursions** during training.
- Budget: 500k steps × 3 seeds (build plan) — extend toward the guide's 1–3M × 5 seeds if
  the driver is not adversarial enough.
- Useful-adversary checks: faster than pure pursuit; violations cluster at corner entries;
  no jerking / spinning / reversing; with the filter, violations drop while lap-time loss
  stays bounded. Freeze checkpoints before evaluation.

## 10. Demo 2 (ROS 2 Jazzy + Nav2)

```text
controller_server → velocity_smoother → /cmd_vel_presafe → safefilter_node → /cmd_vel_smoothed
                  → collision_monitor (independent last line of defence) → /cmd_vel
```

- Remap the smoother output to `/cmd_vel_presafe` so the stock Collision Monitor config
  (reads `cmd_vel_smoothed`) is unchanged.
- Support both `Twist` and `TwistStamped` via a parameter; set `enable_stamped_cmd_vel`
  explicitly on every node (do not rely on the Jazzy default).
- Inputs: `/amcl_pose` or `/odometry/filtered` with covariance; top-K obstacle clusters from
  `/local_costmap/costmap` as squared-distance constraints.
- Model: 5-state diff-drive velocity-lag, uniform Δt = 0.05 s, N = 20 (1 s), standstill
  terminal set; TurtleBot3 Waffle: radius 0.22 m, v ∈ [−0.26, 0.60] m/s, |ω| ≤ 1.8 rad/s.
- Node at 20–50 Hz. Watchdog on **receipt time**: zero velocity if odometry older than
  100 ms or no command for 200 ms. Publish RViz tube markers and an `/intervention` topic.
- Gazebo Harmonic + `nav2_bringup tb3_simulation_launch.py`; delay-injector node 40–80 ms.
- Python node first; a Nav2 controller plugin is out of scope for v1.0.

## 11. Evaluation protocol

### 11.1 Variants (identical frozen policy, paired seeds)

| ID | Description |
|---|---|
| B0_no_filter | raw SAC |
| B1_ecbf_qp | relative-degree-2 exponential CBF-QP |
| B2_nominal_psf | acados PSF, zero tightening |
| B3_tube_mpc | constant worst-case margin + LQR feedback |
| B4_oracle_mpc | true model, zero latency, exact state (lap-time reference) |
| M_full_quad | full safefilter, quadrature (headline) |
| M_full_mink | full safefilter, Minkowski |
| A1_no_ens / A2_no_lat / A3_no_est | one tightening source off |
| A4_no_cert | certainty gate off |
| A5_uncal | uncalibrated ensemble variance |
| A6_sqp_full | SQP (max_iter 5) instead of SQP-RTI |

### 11.2 Suites (build plan) and episode counts

1. Spielberg domain-randomised: 50 paired seeds × 2 laps.
2. Hockenheim unseen track: 50 paired seeds × 2 laps.
3. Shock suite on Spielberg: 30 seeds, wet patch at a T3 apex + 2 s GNSS tunnel.
4. Covariance mis-scaling ×{0.5, 1, 2} (guide) for estimator consistency.

For any headline "< 1 %" claim, extend the relevant suite to **≥ 299 episodes** (blocks of
500 until the CI width target or a max count). Seeds: spawn per-episode seeds from one
master seed; reuse identical seeds across variants.

### 11.3 Metrics and statistics

Violation rate/severity/duration; intervention rate and magnitude, steering jerk; lap-time
(median [IQR], loss vs B4); timing p50/p95/p99/max per stage and deadline-miss rate;
infeasibility and tier activations; ensemble coverage/calibration. Statistics:
Clopper–Pearson for rates, McNemar for paired binary outcomes, Wilcoxon signed-rank for
paired continuous, bootstrap CIs (10,000) for medians/p99, Holm correction. **Never discard
failed or outlier seeds.** Mandatory failure analysis: friction cliff mid-corner, GNSS
blackout > 5 s, chattering without the rate term.

### 11.4 Reproducibility

Every run writes a manifest: git SHA, dirty flag, resolved config, `uv.lock` hash, seeds,
acados version, host info. Same seeds ⇒ identical Parquet hashes (M4 gate). Seed
`random`, `numpy.random.default_rng`, `torch.manual_seed`, gymnasium resets from config.
Experiment tracking with W&B (or MLflow) is optional and only mirrors the manifest
(config + git SHA + metrics). The Parquet logs and manifests stay the source of truth.

### 11.5 Correctness cross-checks (written from scratch)

These are independent oracles. They catch bugs that a single implementation hides:

| Check | Card | Assertion |
|---|---|---|
| CasADi/IPOPT backend vs acados backend | M1 | same `u_safe` on shared random problems (tolerance in the card) |
| Model derivatives | M2 | CasADi Jacobians vs central finite differences of the NumPy model |
| Nominal filter safety | M1 | property test: exact model + nominal filter ⇒ zero violations |
| CBF-QP baseline | M9 | own implementation (no external safety library), checked on a 1-D toy |
| Monte Carlo harness + statistics | M4, M12 | own code; Clopper–Pearson / McNemar checked against `scipy.stats` |
| Benchmark regression | M4+ | frozen-seed golden metrics (`tests/regression`, `@pytest.mark.slow`) |

## 12. Tunable defaults (disputed values)

Defaults follow the build plan. Alternatives are worth a sweep or a fallback.

| Topic | Default (source) | Alternatives (source) |
|---|---|---|
| Horizon, Demo 1 | N = 30, 15 × 20 ms + 15 × 60 ms = 1.2 s (plan) | N = 40, dt = 50 ms (guide); N = 25, dt = 40 ms (report) |
| Control rate | 50 Hz nominal, 100 Hz on workstation (plan) | — |
| Deadline / timing target | `deadline_s = 0.008`; p50 < 4 ms, p99 < 10 ms (plan) | < 20 ms (guide); CI runners < 25 ms (plan) |
| NLP solver | SQP_RTI (plan, guide) | SQP max_iter 5 (ablation A6) |
| QP | PARTIAL_CONDENSING_HPIPM, cond_N = 5, hpipm_mode BALANCE, iter_max 50 (plan) | cond_N ≈ N/4 (guide) |
| Hessian / reg | GAUSS_NEWTON, regularize PROJECT (plan) | — |
| Integrator | ERK, 4 stages, 2 steps (plan) | IRK if stiff at high slip |
| Terminal set Demo 1 | steady-cornering corridor (plan) | low-speed set (guide) |
| Certainty threshold ξ | 0.35 (plan) | 0.7–0.9 (UPSi paper), 0.8 (guide) — sweep {0.35, 0.5, 0.7, 0.9} |
| Ensemble net | 2 × 64 SiLU, full data + shuffle (plan) | 3 × 128 SiLU, bootstrap (guide) |
| Calibration | split conformal (plan) | isotonic (guide; benchmark) |
| Low-speed blend | logistic below 1.2 m/s (plan) | switch below 3 m/s (guide) |
| Vehicle | m = 1,250 kg, I_z = 1,850 (plan) | 1,300 kg, I_z ≈ m l_f l_r (guide) |
| Latency range | {0, 20, 40, 60} ms + 0–8 ms jitter (plan) | U[10, 80] ms (guide) |
| Margin combination | quadrature (plan) | Minkowski (variant) |
| SAC budget | 3 seeds × 500k steps (plan) | 5 seeds × 1–3M steps (guide) |
| Unfiltered violation target | gate ≥ 20 % (guide); aim > 80 % (plan) | — |
| MC size | 13 variants × 130 episodes (plan) | blocks of 500 until CI width (guide); ≥ 299 for "< 1 %" |
| Demo 2 topics | smoother → `/cmd_vel_presafe` → node → `/cmd_vel_smoothed` (guide) | node → `/cmd_vel_safe` + reconfigure CM (plan) |
| Config system | Hydra YAML in `configs/` (plan) | — |
| Logging | Parquet + run manifest; Rerun `.rrd` optional; W&B optional (plan) | — |

## 13. Engineering rules

- **Dependencies:** core = numpy, scipy, casadi (≤ 3.8.1, matching acados v0.6.1);
  `acados_template` comes from the pinned acados checkout (Docker). Extras: `learn` (torch),
  `rl` (gymnasium, SB3), `bench` (hydra, pandas, pyarrow), `viz` (matplotlib), `dev`, `docs`
  (Zensical). `import safefilter` must not import torch, gymnasium, rclpy or SB3 (tested).
- **Typing/style:** mypy strict on `src/`, ruff (numpy docstrings), frozen dataclasses for
  configs and results, Protocols for interfaces, SI units in names or docstrings.
- **acados:** generate code into `build/acados/<unique_name>/` (gitignored); one solver per
  process with a unique name in parallel runs; cache generated solvers by a config hash.
- **Tests:** `tests/unit` (fast, pure NumPy), `tests/property` (Hypothesis invariants:
  tightening monotone in covariance and latency, Minkowski ≥ quadrature, pass-through
  idempotence, input feasibility under NaN/extreme inputs), `tests/integration`
  (`@pytest.mark.acados`), `tests/regression` (frozen-seed golden metrics, `@pytest.mark.slow`).
- **Platforms:** Docker image (Ubuntu 24.04, Python 3.12) is the reference; host venv
  (Python 3.11 via uv) for fast iteration without acados; CI on 3.11 and 3.12.
- **Compute routing** (details: `GETTING_STARTED.md` §8; the workload is CPU-bound):
  laptop (8 GB GPU, 32 GB RAM, 20 threads) for development, tests and agent gates;
  workstation (48 GB GPU, 128 GB RAM) for SAC and ensemble training, medium Monte Carlo
  and Gazebo; RWTH CLAIX (Apptainer from the Docker image, Slurm arrays, CPU only) for
  final sweeps; Colab only for the tutorial notebook (emergency fallback for training). No cloud GPU (Brev) for this project: the training jobs are small.

## 14. Risks and fallback scope

| Risk | Mitigation |
|---|---|
| RTI solver failures | residual + slack checks, deadline, backup tail, log reason |
| Terminal set hard to certify | sampled invariance check; lower v_t; low-speed set |
| Over-conservatism | stage-wise tightening, quadrature, 85 % cap, report intervention cost |
| Overconfident ensemble | chirp excitation data, conformal calibration, certainty gate, AUROC check |
| Latency jitter | local delay bound, not worst case |
| Inconsistent estimator | covariance ×{0.5, 1, 2} stress tests |
| Unstable RL training | multiple seeds, keep checkpoints |
| Fragile acados build | pinned tag in Docker, CI builds the image |
| ROS timing | receipt-time watchdog; Collision Monitor stays last line |
| Scope creep | **fallback scope: kinematic model + nominal filter + L2 tightening + Nav2 node** |

## 15. Key references (reading order)

1. Rawlings, Mayne & Diehl — *MPC: Theory, Computation and Design* (terminal ingredients).
2. Mayne, Seron & Raković 2005 — tube MPC; Mayne et al. 2006 — robust output feedback.
3. Ames et al. 2019 — CBFs; Gurriet et al. 2020 — backup-controller safe sets.
4. **Wabersich & Zeilinger 2021** (arXiv:1812.05506) — the PSF and Algorithm 1.
5. Tearle et al. 2021 — racing PSF; Hewing, Kabzan & Zeilinger — cautious GP-MPC.
6. Chua et al. 2018 (PETS); Lakshminarayanan et al. 2017; Seitzer et al. 2022 (β-NLL);
   Kuleshov et al. 2018 (calibration).
7. Kalaria, Lin & Dolan (arXiv:2109.07101) — delay handling.
8. **UPSi**: Frauenknecht, Kesper, Mayfrank, Hose & Trimpe (arXiv:2604.26836, RLC 2026).
9. Dyna-SAuR (arXiv:2604.25508); *A Decade of Learning-Based Control* (arXiv:2610.29187).
10. Verschueren et al. — acados.
11. Surveys for related-work framing: Hewing, Wabersich, Menner & Zeilinger 2020,
    *Learning-Based MPC: Toward Safe Learning in Control* (Annu. Rev. Control Robot.
    Auton. Syst.); Brunke et al. 2022, *Safe Learning in Robotics* (same journal;
    arXiv:2108.06266).
12. Reference implementations to compare with (not dependencies): do-mpc,
    safe-control-gym.

The arXiv IDs in items 4, 7, 8, 9 and 11 were checked against arxiv.org (titles and authors
match). Check any new citation the same way before it goes into the report.

Full literature tables, bibliography and interview preparation: `docs/research/guide.md`
(and the original PDFs in `docs/research/source/`, kept locally, not in git).

## 16. Presentation deliverables (M12; minimum demo from M7)

All of these are **generated from logs** by `benchmarks/make_figures.py` (and
`benchmarks/make_media.py` for animations). One shared `safefilter_style.mplstyle`:
IEEE column widths (3.5 in / 7.16 in), 8–9 pt fonts, colourblind-safe palette, 300 dpi
PDF/SVG. Colours: full safefilter `#1A73E8`, unfiltered `#D93025`, nominal PSF `#FA903E`,
tube MPC `#12B5CB`, ECBF-QP `#7F8C8D`, oracle `#111111` (build plan §12.1).

**Diagrams: no Mermaid.** Architecture and flow diagrams are hand-written SVG in
`docs/assets/` (same palette, `<title>`/`<desc>` for accessibility). Render-check them with
`uv run --with cairosvg python -c "import cairosvg; cairosvg.svg2png(url='docs/assets/x.svg', write_to='/tmp/x.png')"`.
Interactive visuals on the project page are plain HTML + JS (or a small self-contained
React component) placed in `docs/assets/` and embedded in the Zensical page.

### 16.1 Minimum demo (first at M7, refreshed at M12)

1. `docs/assets/hero.gif` (≤ 5 s loop, < 5 MB): the same SAC policy on a Spielberg corner, unfiltered
   (leaves the track) vs filtered (stays inside, tube visible).
2. Violations-vs-interventions scatter: one point per variant with 95 % CI crosses.

### 16.2 Figures (build plan, 7 + 3 supplementary)

| Fig | Content |
|---|---|
| 1 | Top-down track trace + hairpin inset: unfiltered vs filtered, shaded safe tube |
| 2 | Pareto: lap-time loss vs oracle (%) × violation rate (%), bootstrap CI crosses, every variant |
| 3 | Ablation matrix: violation rate and max excursion per tightening source, three regimes (nominal, 60 ms latency, low friction + GNSS tunnel) |
| 4 | Ensemble calibration: reliability curve + certainty/margin time series through the wet patch |
| 5 | Timing: stacked per-stage bar + empirical CDF with p50/p99, 10 ms and 20 ms deadline lines |
| 6 | Intervention trace: proposed vs filtered steering and throttle + stacked margins along one lap |
| 7 | Demo 2: RViz corridor overlay + min obstacle distance / solve-time box plots (30 trials) |
| S1 | Lap time vs friction μ, per variant |
| S2 | Tightening margin along one lap (by source) |
| S3 | Solve-time histogram with p50/p99 |

### 16.3 Animations

- Top-down racing animation (matplotlib `FFMpegWriter`, 1080p, 50 fps): proposed action (red),
  filtered action (blue), predicted horizon inside the safe tube, margin HUD, certainty gauge.
- Rerun `.rrd` recordings of showcase episodes (footprints, horizon tubes, solve time,
  certainty, intervention norm) so reviewers can scrub the timeline.
- Demo 2: rosbag2 MCAP + split-screen Gazebo / RViz2 capture with tube markers.

### 16.4 Video (≤ 90 s; build-plan storyboard, ~75 s)

The storyboard below is a design target, not a record of what happened. The
simulation release reel uses available replays: synthetic smoke, historical
Spielberg (not reverified), and one filtered Gazebo trial. The local Gazebo
sweep showed no unfiltered collision, so the proposed collision-contrast shot
is not in the reel.

| Time | Shot |
|---|---|
| 0:00–0:08 | Split screen: unfiltered SAC leaves Spielberg T3; filtered car holds the line |
| 0:08–0:20 | Animated architecture (planner → safefilter → plant), three tightening bars |
| 0:20–0:36 | Top-down animation: tube widens on the wet apex and the GNSS tunnel |
| 0:36–0:48 | Latency injected (60 ms): plain nominal PSF fails, latency-aware filter holds; then Fig. 2 and Fig. 5 |
| 0:48–1:04 | Demo 2 split screen: unfiltered Nav2 clips an obstacle, `safefilter_node` bends around it |
| 1:04–1:15 | `pip install` + 10-line usage snippet, repo / docs / report links |

Every number spoken or shown comes from the final results table.

### 16.5 Written outputs

- **Report** (`paper/`, IEEEtran, 6 pages): intro and deployment gap; related work (§15);
  problem formulation; derivations of (a) the safety-filter OCP, (b) terminal set ⇒ recursive
  feasibility for the nominal filter, (c) margins from ensemble spread, (d) delay compensation,
  (e) single-track model with Fiala/Pacejka tyres; implementation (acados, ROS 2 chain);
  results (table + Figs. 2–5, 7); failure analysis; limitations (claims stay inside §1.2).
- **Slides** (9): title + hero GIF; the gap; architecture; equations; Demo 1 setup;
  Pareto + ablation; timing + wet-patch trace; Demo 2; engineering quality and limitations.
- **README** (rewrite at M12): hero GIF first, badges, 3-sentence summary, install, 10-line
  usage example, results table, architecture SVG (§3), one-command demos, citations.
- **Project page** (Zensical on GitHub Pages): video, figures, `.rrd` downloads, report PDF.
- **Tutorial** (M10): Colab notebook *"A predictive safety filter from scratch"* on the
  CasADi backend (no acados needed).
