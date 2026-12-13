<!-- Converted from docs/research/source/research-guide.docx (12 Dec 2026). Bare numbers after sentences are citation markers into the original's bibliography. Where this disagrees with docs/design/spec.md, the spec wins. -->

# safefilter: research and build guide (sources checked on 12 Dec 2026)

This guide uses your recommended defaults: Docker first, ROS 2 Jazzy as the primary platform, and the race car as the main quantitative demo. I checked your Microsoft 365 workspace for an existing safefilter plan, but I used nothing from it so the project stays independent of the internship. Image generation failed in this session, so the diagrams below are text. I mark anything I couldn't open and confirm as UNVERIFIED.

## 1. Executive summary

What to build. safefilter is a pip-installable library built around one call, sf.filter(x_hat, u_proposed, t_meas). It solves the Wabersich–Zeilinger predictive safety filter (PSF): it changes the proposed input as little as possible while keeping a feasible backup plan into a terminal safe set 2. The optimisation runs in acados. Each uncertainty source (ensemble, latency, state estimator) plugs in as a separate tightening module. The ROS 2 code lives in its own package.

Minimum credible demo. On one TUMFTM circuit, run an aggressive SB3 SAC driver three ways: unfiltered, with the nominal PSF, and with the tightened PSF. Randomise friction, latency and noise. Report:

- violation rate with exact binomial confidence bounds
- size of the filter's interventions
- lap-time loss
- solve-time p50 and p99

Add a 60–90 s video. The TurtleBot3/Nav2 demo only needs to prove ROS 2 integration.

The evidence for these choices:

- Hewing et al. pre-computed the variance along the previous MPC solution, so the constraints stayed fixed during optimisation. That reached 99.8 % of solves under 20 ms 1.
- acados ships zero-order robust optimisation (zoRO) tools built on the same idea 13.
- UPSi combines the ensemble's noise estimates and uses a Kalman-gain "certainty" measure to stop the planner exploiting the model where it is wrong 4.

## 2. Literature review (in learning order)

| # | Source | Claim | Method | Value for safefilter |
|---|---|---|---|---|
| 1 | Rawlings/Mayne/Diehl, MPC: Theory, Computation & Design, 2nd ed., free PDFs 12 | The standard reference for MPC theory | Textbook | Terminal sets, recursive feasibility, numerics |
| 2 | Mayne, Seron, Raković, Automatica 41(2), 2005 11 | Robust MPC for constrained linear systems with bounded disturbances | Tube MPC | Tube baseline |
| 3 | Mayne, Raković, Findeisen, Allgöwer, CDC 2006 10 | Robust output-feedback MPC = stable estimator + tube MPC | Tube for the estimation error | Template for tightening by estimator covariance |
| 4 | Köhler et al., IEEE TAC 2021 (seen only in a reference list) 4 | Efficient robust nonlinear MPC framework | Constraint tightening | Justifies the geometric ε_i schedule |
| 5 | Ames et al., ECC 2019, pp. 3420–3431 (seen only in a reference list) 2 | Control barrier function (CBF) theory | CBF-QP | CBF-QP baseline |
| 6 | Gurriet et al., IEEE Access 2020 9 | A stabilising backup controller is enough to define an implicit safe set; Segway filter ran at 800 Hz | Backup CBF | Backup controller and backup-CBF baseline |
| 7 | Li & Bastani, ICRA 2020 36 | Model-predictive shielding: a backup controller overrides the learned policy when needed | Tube nonlinear MPC as backup, with tubes estimated from samples | Design of the shielding fallback |
| 8 | Wabersich & Zeilinger, Automatica 2021 (arXiv:1812.05506) 2 | Any RL policy can be made safe "out of the box" | Minimise ‖u_L − u_0‖ subject to tightened constraints and a terminal set, with a shrinking-horizon backup | Baseline to reproduce |
| 9 | Tearle et al., 2021 8 | Racing PSF keeps a dynamic bicycle model on track; safe set built by convex approximation and extended online | Racing PSF | Closest template for Demo 1 |
| 10 | Wabersich et al., IEEE Control Systems Magazine 2023 35 4 | Survey linking Hamilton–Jacobi reachability, CBFs and predictive filters | Survey | Positioning in the field |
| 11 | Hewing et al., Annual Review, 2020; Brunke et al., Annual Review, 2022 (seen only in reference lists) 2 4 | Overviews of learning-based MPC and safe learning | Reviews | Taxonomy |
| 12 | Hewing, Kabzan, Zeilinger, cautious GP-MPC 1 | Chance constraints via probabilistic reachable sets; racing at 20 ms | Gaussian-process residual model plus constraint tightening | Template for covariance tightening |
| 13 | Chua et al., PETS, NeurIPS 2018 7 | Probabilistic ensembles capture both noise and model uncertainty; 5 members were enough | Gaussian NLL loss with bootstrapped training sets | Ensemble design |
| 14 | Seitzer et al., ICLR 2022 6; Kuleshov et al., ICML 2018 21 | Standard NLL training can give poor but stable fits; any regressor can be recalibrated | β-NLL loss; recalibration | Loss choice and calibration checks |
| 15 | Kalaria, Lin, Dolan (arXiv:2109.07101) 5 | A fixed 0.2 s worst-case delay made the controller too slow to react | Shift the initial state by an estimated delay bound; model the steering actuator as a first-order ODE | Latency module |

### 2.1 The three 2024–2026 papers you asked about

- UPSi. This is a real paper. Title: "Uncertainty-Aware Predictive Safety Filters for Probabilistic Neural Network Dynamics", by Frauenknecht, Kesper, Mayfrank, Hose and Trimpe. The authors are at DSME, RWTH Aachen, and FZ Jülich (ICE-1) 4. The arXiv ID is 2604.26836, it was presented at RLC 2026 in Montréal, and the code is MIT-licensed 34. What the paper does 4:
- Combines the ensemble members' noise variances by inverse-variance weighting (Σ̄) and treats disagreement between members as model uncertainty (Σ̂).
- Defines a gain G = Σ̄(Σ̄ + Σ̂)⁻¹. A state–input pair counts as "certain" when tr(G)/n ≥ ξ.
- Proves that its ellipsoidal tubes contain the true reachable sets under stated assumptions.
- In practice it uses a simpler Gaussian tube propagation and drops some terms. The authors say these simplifications "break the formal guarantees". Infeasibility is handled with the Wabersich–Zeilinger backup scheme plus soft constraints.
- Settings used: ξ = 0.9 / 0.7 / 0.9 and N = 10 / 15 / 9 across the three test systems. The listed limitations are these simplifications and slow convergence of the filter's optimisation.
- Dyna-SAuR (arXiv:2604.25508). Real paper by Eisele, Frauenknecht, Solowjow and Trimpe. It learns a scalable safety filter and a policy from an uncertainty-aware model. The filter avoids failures and high-uncertainty regions, and the paper reports two orders of magnitude fewer failures on CartPole and MuJoCo Walker 33. The arXiv page states no venue, so the venue is UNVERIFIED.
- "A Decade of Learning-Based Control: From Theoretic Foundations to Practical Deployment" (arXiv:2610.29187, 21 Oct 2026). Real paper by Schoellig, Müller, Trimpe, Zeilinger and coauthors. It is a tutorial based on ten years of CDC invited sessions and comes with code and a website 3. Venue: UNVERIFIED.

What this changes in the design:

- Add a certainty gate.
- Propagate only the noise part of the uncertainty.
- Use the simplified tube at runtime and label it heuristic.
- Reuse the shifted-backup scheme.
- Keep the learned model a small residual on top of the physics model so the solver stays real-time.

## 3. Open-source tools

| Tool | What I verified | Recommendation |
|---|---|---|
| acados | Under active development: commits within days, HPIPM QP solver, SQP-type solvers 32. Python interface has ROS 2 options and partial-condensing settings 16. Release notes after v0.6.0 contain both a CasADi ≤3.7.2 pin (#1910) and CasADi 3.8.1 compatibility (#1911) 13. Licence UNVERIFIED. | Core dependency. Let acados_template choose the CasADi version. |
| CasADi, do-mpc | Version and licence UNVERIFIED in this session | CasADi comes in through acados only. Don't depend on do-mpc. |
| safe-control-gym | Ships MPSC, CBF and neural-network CBF filters plus GP-MPC 31 | Use only to cross-check baselines |
| cbfpy | MIT, JAX-based, v0.1.0, last commits about 3 months ago 30 | Write your own small CBF-QP instead; cite cbfpy |
| Stable-Baselines3 | 2.9.2 (26 Oct 2026) is the last release supporting Python 3.10; 2.9.0 needs torch ≥ 2.8 and gymnasium < 2.0 15 | Optional rl extra only |
| TUMFTM racetrack-database | LGPL-3.0; 20+ circuits with centrelines, track widths and racelines; last commit 5 years ago 24 | Download at runtime; don't bundle in the repo |
| ROS 2 Jazzy / Lyrical | Jazzy: long-term support until May 2029, Ubuntu 24.04 is Tier 1, Docker images available 29. Lyrical: long-term support until May 2031 28 | Jazzy now; port to Lyrical later |
| Nav2 | Controller plugins return TwistStamped 20. Collision Monitor has an enable_stamped_cmd_vel setting 19. TurtleBot3 simulation launch file is in nav2_bringup 14 | Demo only |
| uv / pixi | uv is MIT/Apache-licensed and very active (0.13.14) 27. pixi is built on conda and is used for ROS 2 Windows builds 26 | uv for the library; pixi is optional |
| MkDocs → Zensical | Material for MkDocs is in maintenance mode, with fixes until 5 May 2027. MkDocs 1.x had no releases for 18 months. Zensical (MIT) reads mkdocs.yml and reimplements mkdocstrings, but has no gh-deploy 25 (secondary source) | Write mkdocs.yml and build with Zensical; keep a pinned Material version as fallback |

## 4. Data and simulation

Do real public datasets help? Real track geometry helps a lot, and the TUMFTM data is LGPL, so keep attribution and download it at runtime 24. Real trajectory datasets add little here:

- highD is free only for non-commercial use, requires an application, and can't be redistributed 23.
- The CommonRoad scenarios repository is BSD-3 licensed 22, but it's optional.
- inD terms: UNVERIFIED.

Synthetic plan. All values below are engineering estimates. Swap them for a cited parameter set before publishing.

| Quantity | Starting value (estimate) | Randomisation |
|---|---|---|
| Mass, yaw inertia | 1300 kg; I_z ≈ m·l_f·l_r | ±10 %, ±15 % |
| Friction μ | 1.0 | U[0.7, 1.1]; out-of-distribution test at 0.5 |
| Tyres (Pacejka B, C) | C ≈ 1.3–1.9; D = μ·F_z | B ±10 % |
| Measurement noise | position 0.05 m, yaw 1°, speed 0.05 m/s | ×{0.5, 1, 2} |
| Total latency | 30 ms | U[10, 80] ms ± jitter |
| Steering lag | first-order ODE (form from Kalaria 5), τ ≈ 0.1 s | ±50 % |

Sample budget (estimate). Hewing et al. learned only the unmodelled velocity dynamics, a 5-input, 3-output map 1. Do the same and start with about 2×10⁵ transitions (≈1.1 h of simulation at 50 Hz). Then plot learning curves at 10⁴, 3×10⁴, 10⁵ and 3×10⁵ transitions. Stop adding data when doubling it changes held-out NLL by less than 2 % and coverage by less than 2 percentage points.

## 5. Methodology

### 5.1 Plant models

These equations are standard; the citations cover the state and input definitions.

```text
Kinematic bicycle (first baseline), x=[X,Y,ψ,v], u=[a,δ]
β=atan(l_r·tanδ/(l_f+l_r)); Ẋ=v·cos(ψ+β); Ẏ=v·sin(ψ+β); ψ̇=v·sinβ/l_r; v̇=a
Dynamic bicycle, x=[X,Y,φ,v_x,v_y,ω], u=[d,δ]
v̇_x=(F_rx − F_fy·sinδ + m·v_y·ω)/m
v̇_y=(F_ry + F_fy·cosδ − m·v_x·ω)/m
ω̇=(F_fy·l_f·cosδ − F_ry·l_r)/I_z
α_f=−atan((ω·l_f+v_y)/v_x)+δ ;  α_r=atan((ω·l_r−v_y)/v_x)
Pacejka F_y=D·sin(C·atan(B·α)); linear-tyre baseline F_y=B·C·D·α (slope at α=0)
Steering lag (optional state): δ̇_a=K_δ(δ_cmd−δ_a)
Differential drive: Ẋ=v·cosθ, Ẏ=v·sinθ, θ̇=ω, v̇=(v_cmd−v)/τ_v; wheel limit |v ± ω·b/2| ≤ v_w,max
Track in Frenet coordinates: ṡ=(v_x·cosμ − v_y·sinμ)/(1−nκ); ṅ=v_x·sinμ+v_y·cosμ;
constraint −w_r(s)+b/2 ≤ n ≤ w_l(s)−b/2
```

- The state and input definitions and the 20 ms Runge-Kutta discretisation follow cautious GP-MPC 1. The steering-lag ODE follows Kalaria 5.
- Discretise with explicit RK4.
- The dynamic model divides by v_x, so switch to the kinematic model below about 3 m/s (estimate).
- Build order: kinematic model first, then the dynamic model with linear tyres, then Pacejka.

### 5.2 Nominal predictive safety filter

```text
min_{u_0..u_{N-1}, ξ≥0}  ‖u_0 − u_L‖²_R  + w_ξ·1ᵀξ
s.t. x_0 = x̂ predicted forward to t_meas + τ̂
x_{i+1} = F_RK4(x_i, u_i)
h(x_i, u_i) ≤ −m_i + ξ_i      (track, speed, lateral accel, inputs)
x_N ∈ S_t                      (hard terminal constraint)
```

- Tightening schedule. Shrink the constraints as X̄_i = {A_x·x ≤ (1−ε_i)·1} with ε_i = ε(1−√ρ^i)/(1−√ρ). A cautious start is ρ ≈ 1 and ε ≈ 1/N 2.
- Infeasibility. If the problem has no solution, reuse the tail of the previous solution with a shrinking horizon. When the horizon reaches zero, apply the terminal controller 2. The same paper's pendulum example also reproduces as a milestone: h = 0.02 s, N = 50, constraint −90° ≤ α ≤ 190°, |u| ≤ 0.7 2.
- Terminal set (my design). Use states with low speed v ≤ v_t, small lateral offset n and small heading error μ. Bound v_t by √(μ_min·g/κ_max) over a lookahead window. Check invariance by offline sampling, as in the paper's appendix 2. Tearle et al. derive a more principled safe set 8.
- Starting values (to tune). dt = 50 ms and N = 40, so the horizon must cover braking: N·dt ≥ (v_max − v_t)/a_brake. For reference, Hewing used 20 ms and N = 30 1.

acados settings:

- Solver: real-time iteration (SQP-RTI) for 50–100 Hz; full SQP for offline reproduction.
- QP solver: partial-condensing HPIPM with qp_solver_cond_N around N/4; this setting only applies to partial condensing 16.
- Hessian: Gauss–Newton. Warm-start by shifting the previous solution.
- Treat any status other than success, an exceeded deadline, or a large constraint residual as a reason to switch to BACKUP.
- Log time_tot every step.
- The option strings are UNVERIFIED in this session; check them against the AcadosOcpOptions docs.

### 5.3 Probabilistic ensemble

- What it learns. A residual on the velocity states only, from inputs (v_x, v_y, ω, d, δ) 1.
- Architecture. 5 members, since PETS found 5 sufficient 7. Each is a 3×128 SiLU network (estimate) that outputs a mean and a log-variance. Bound the variance, because PETS warns that variance can take arbitrary values out of distribution 7.
- Normalisation. Z-score inputs and outputs using training-set statistics.
- Loss and data splits. Use Gaussian NLL 7 or β-NLL with β = 0.5 6. Give each member its own bootstrap resample 7. Split train/validation/test by episode, not by transition. Keep an out-of-distribution set with unseen friction and an unseen track.
- Uncertainty split. Follow UPSi: combine the members' noise estimates into Σ̄, measure model uncertainty Σ̂ from disagreement, and compute certainty as tr(G)/n 4.
- Calibration checks. Look at z-score histograms and reliability curves, and check coverage at prediction steps 1, 5 and N. Optionally apply isotonic recalibration 21.
- Is the spread informative? Measure how well model uncertainty separates in-distribution from out-of-distribution data (AUROC), and the Spearman correlation between uncertainty and actual error. If AUROC is below about 0.7 (estimate), don't use the spread to relax constraints. Never claim calibrated probabilities without coverage evidence.

### 5.4 Constraint tightening, in stages

| Stage | Method | What you can claim |
|---|---|---|
| L0 | Constant margin per constraint | Empirical only |
| L1 | Geometric ε_i schedule (Wabersich/Köhler) | Safety with probability ≥ p_S, if the paper's assumptions and error bound hold 2 |
| L2 | Covariance tube frozen along the previous solution: P_{i+1} = A_i·P_i·A_iᵀ + Σ̄_i. Half-space constraints: b − Φ⁻¹(p)·√(hᵀPh). Track width: r − √(χ²₂(p)·λ_max) 1 | Chance-constraint approximation (assumes Gaussian, linearised); not a guarantee |
| L3 | Certainty gate g ≥ ξ 4 | Avoids exploiting the model; still empirical |
| L4 (stretch) | UPSi's rigorous ellipsoidal tubes, or acados zoRO 13 | Formal only under Lipschitz and consistency assumptions 4 |

- Latency. Predict x₀ forward using the buffered inputs over a local upper bound on the delay, τ̂ = t̂_c + t_a, where t̂_c can be estimated with an adaptive Kalman filter 5. Then add only the residual position margin, roughly ‖ẋ‖_max·Δτ (my derivation). Avoid one large worst-case delay: in Kalaria's tests a fixed 0.2 s bound led to a collision 5.
- Estimator covariance. Start the tube from P₀ = P_EKF predicted forward over τ̂. A deterministic guarantee needs a bounded estimation-error set, as in Mayne et al. 2006 10.
- Avoiding double counting.
- Don't add model disagreement to P; it only drives the gate.
- Train the residual on ground-truth simulator states, or Σ̄ will absorb measurement noise.
- If the delay is already handled by state prediction, add only the remaining Δτ margin.
- Recursive feasibility. It holds only for the nominal filter with an exact model and an invariant terminal set. SQP-RTI adds no guarantee of its own, so always check constraint residuals.

### 5.5 Backup and runtime state machine

- NOMINAL → BACKUP_TAIL when the solve fails, the deadline is exceeded, or the residual exceeds tolerance. BACKUP_TAIL applies the shifted previous plan with feedback, u = ū_i + K(x − x̄_i). This is the same backup UPSi uses 4.
- BACKUP_TAIL → TERMINAL when the stored plan runs out. TERMINAL tracks the centreline with a speed cap; the differential-drive robot brakes to a stop.
- → STOP when the state estimate is stale, certainty stays below ξ_min for M steps, or inputs contain NaN.
- Back to NOMINAL only after K consecutive successful solves.
- Log every transition with a reason code.
- In the demos, call this "certified in simulation under stated assumptions". It is not a real-world safety certification.

### 5.6 Unsafe RL driver

- Algorithm. SB3 SAC 15.
- Observation. (v_x, v_y, ω, n, μ, previous action, curvature at 10 lookahead points).
- Action and reward. Action (a, δ) ∈ [−1, 1]². Reward = progress along the track minus a small penalty on action changes. The only safety signal is episode termination when the car leaves the track.
- Training budget (estimate). 1–3 M steps across 5 seeds. Pick the checkpoint where lap completion is at least 30 % and the unfiltered violation rate is at least 20 %.
- Checks that it's a useful adversary, not just a bad controller:
- It makes faster progress than a pure-pursuit baseline.
- Its violations cluster at corner entries, not at random.
- It doesn't jerk, spin, or reverse.
- With the filter, violations drop while lap-time loss stays bounded.

## 6. Reference architecture

```text
planner ──u_L──┐   estimator ──x̂,P,t──┐
▼                       ▼
┌──────────── safefilter.core ───────────────────┐
│ Monitor/StateMachine (watchdog, deadline)      │
│  → DelayCompensator (input buffer) → x0        │
│  → Tightening[ Ensemble | Latency | Estimator ]│
│        → margins m_i, certainty gate           │
│  → OCP (acados, code generated once)           │
│        ok → u*_0 | fail → Backup(tail→terminal)│
│ Logger: StepRecord → preallocated → Parquet    │
└──────────────────────┬─────────────────────────┘
▼ u_safe → sim / ROS 2
```

```python
sf = SafetyFilter(model=DynamicBicycle.from_yaml("car.yaml"),
constraints=track.constraints(), terminal=track.terminal_set(v_t=8.0),
tightening=[EstimatorCovariance(), LatencyMargin(p99_s=0.03),
EnsembleTube("ens.npz", p=0.95, certainty_min=0.8)],
config=FilterConfig(dt=0.05, N=40, solver="SQP_RTI", deadline_s=0.008))
r = sf.filter(x_hat, u_rl, t_meas, P_hat)  # r.u, r.mode, r.intervention, r.margins, r.status, r.t_solve
```

Timing budget at 100 Hz (all estimates, to be measured). In the 10 ms period:

- delay compensation: < 0.2 ms
- ensemble evaluation along the horizon (NumPy/ONNX): 0.3–1 ms
- tightening: < 0.3 ms
- acados RTI step: 1–4 ms
- logging: < 0.2 ms

Preallocate the solver, buffers and ensemble weights. Keep torch out of the control loop. A C++ core isn't worth the extra complexity: acados is already compiled C. Revisit only if measured p99 exceeds the deadline.

ROS 2 / Nav2 integration (Demo 2). Use a standalone safefilter_node first. It works with any planner and needs no plugin ABI. Wrapping it as a controller plugin can come later; Nav2 plugins return TwistStamped 20.

```text
controller_server → velocity_smoother → /cmd_vel_presafe → safefilter_node → /cmd_vel_smoothed
→ collision_monitor (independent last line of defence) → /cmd_vel
```

- Remapping. Collision Monitor's example config reads cmd_vel_smoothed and writes cmd_vel 19, so remap the velocity smoother's output to /cmd_vel_presafe.
- Stamped messages. Set enable_stamped_cmd_vel explicitly on every node; Jazzy's default is UNVERIFIED.
- Inputs. /odometry/filtered with covariance, and local-costmap obstacles converted to half-planes.
- Timing (estimates). Run the node at 20–50 Hz. Publish zero velocity if odometry is older than 100 ms or no new command arrives within 200 ms. Measure staleness from receipt time, not message stamps.
- Simulation. Gazebo Harmonic with nav2_bringup's tb3_simulation_launch.py 14.
- Showing interventions. Publish RViz markers for the predicted tube and an /intervention topic.

## 7. Evaluation protocol

- Conditions. Friction, mass, latency and noise as in §4, plus estimator-covariance mis-scaling ×{0.5, 1, 2} to test what happens when the EKF is inconsistent.
- Seeds. Spawn per-episode seeds from one master seed and reuse the same seeds for every method (a paired design). Use at least 5 RL seeds, which count as independent runs.
- Methods compared:
- no filter
- CBF-QP
- nominal PSF
- PSF with L1, L2, L3 tightening
- tube-MPC-style baseline (constant margin plus an LQR feedback term)
- Metrics:
- violation rate and severity
- intervention rate and magnitude
- progress and lap-time loss
- solve time p50 and p99
- infeasibility and fallback rate
- calibration and coverage of the ensemble
- Statistics:
- violation rates: Clopper–Pearson bounds
- paired violation outcomes: McNemar test
- paired lap times: Wilcoxon signed-rank test
- medians and p99: bootstrap confidence intervals
- multiple comparisons: Holm correction
- run in blocks of 500 episodes until the confidence-interval width target or a maximum count is reached
- Plots:
- trajectory overlays
- constraint margin along the track
- intervention heatmap on the track
- solve-time distribution with the deadline marked
- calibration (reliability) diagrams
- violation rate vs latency and vs friction

The chart below shows how many episodes you need. With zero violations, 299 episodes support "below 1 %" and 2,995 support "below 0.1 %" at 95 % confidence. With 1,000 episodes and 0, 1 or 5 violations, the upper bounds are 0.30 %, 0.47 % and 1.05 %.

## 8. Setup (Docker first)

```dockerfile
# docker/Dockerfile — BASE=ubuntu:24.04 (core) or ros:jazzy-ros-base (ROS; tag UNVERIFIED)
ARG BASE=ubuntu:24.04
FROM ${BASE}
ENV DEBIAN_FRONTEND=noninteractive ACADOS_SOURCE_DIR=/opt/acados
RUN apt-get update && apt-get install -y --no-install-recommends git cmake build-essential \
python3-venv python3-dev ca-certificates && rm -rf /var/lib/apt/lists/*
ARG ACADOS_REF=main   # pin to a verified release tag
RUN git clone https://github.com/acados/acados.git $ACADOS_SOURCE_DIR && cd $ACADOS_SOURCE_DIR \
&& git checkout $ACADOS_REF && git submodule update --recursive --init \
&& mkdir -p build && cd build && cmake -DACADOS_WITH_QPOASES=ON .. && make install -j"$(nproc)"
ENV LD_LIBRARY_PATH=/opt/acados/lib
RUN python3 -m venv --system-site-packages /opt/venv && /opt/venv/bin/pip install uv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN uv pip install -e $ACADOS_SOURCE_DIR/interfaces/acados_template \
&& cd $ACADOS_SOURCE_DIR/examples/acados_python/getting_started && python minimal_example_ocp.py
WORKDIR /ws/safefilter
```

- Sources. The build and installation steps follow the acados docs 17 16. The docs recommend starting with minimal_example_ocp.py, which must run from its own folder 16. The Python interface installs the t_renderer template tool automatically 13.
- Why --system-site-packages. It lets the venv see ROS's rclpy in the ROS image.

```bash
docker build -f docker/Dockerfile -t safefilter:dev .
docker build -f docker/Dockerfile --build-arg BASE=ros:jazzy-ros-base -t safefilter:jazzy .
docker run --rm -it -v "$PWD":/ws/safefilter safefilter:dev bash -lc \
'uv pip install -e ".[dev]" && pytest -q && python examples/00_double_integrator_psf.py'
```

First runnable example. A double integrator with a standstill terminal set. Check the acados API calls against your installed version.

```python
import numpy as np, casadi as ca
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
N, dt = 20, 0.1
m = AcadosModel(); m.name = "di_psf"
x, u, uL = ca.SX.sym("x", 2), ca.SX.sym("u", 1), ca.SX.sym("uL", 1)
m.x, m.u, m.p = x, u, uL
m.disc_dyn_expr = ca.vertcat(x[0] + dt*x[1] + 0.5*dt**2*u, x[1] + dt*u)
o = AcadosOcp(); o.model = m; o.solver_options.N_horizon = N; o.solver_options.tf = N*dt
o.solver_options.integrator_type = "DISCRETE"
o.cost.cost_type_0 = "EXTERNAL"; m.cost_expr_ext_cost_0 = (u-uL).T @ (u-uL)
o.cost.cost_type = "EXTERNAL"; m.cost_expr_ext_cost = 1e-6 * u.T @ u
o.constraints.x0 = np.zeros(2); o.parameter_values = np.zeros(1)
o.constraints.idxbu, o.constraints.lbu, o.constraints.ubu = [0], [-1.0], [1.0]
o.constraints.idxbx, o.constraints.lbx, o.constraints.ubx = [0, 1], [-1, -1], [1, 1]
o.constraints.idxbx_e, o.constraints.lbx_e, o.constraints.ubx_e = [0, 1], [-1, 0], [1, 0]
o.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"; o.solver_options.nlp_solver_type = "SQP"
S = AcadosOcpSolver(o)
def psf(x0, u_l):
S.set(0, "lbx", x0); S.set(0, "ubx", x0)
for i in range(N): S.set(i, "p", np.array([u_l]))
return S.get(0, "u") if S.solve() == 0 else None   # None → BACKUP
print(psf(np.array([0.5, 0.9]), 1.0))  # expect braking (negative)
```

Other platforms:

- Ubuntu 24.04 native. Same steps without Docker (system Python is 3.12).
- Ubuntu 22.04 / Humble. System Python is 3.10, and SB3 2.10 drops it 15. Keep the core library compatible with Python 3.10+ and treat Humble as best effort.
- CLAIX. apptainer build sf.sif docker-daemon://safefilter:dev (cluster policy UNVERIFIED).
- Colab. Use it for the ensemble and RL notebooks only.

### Milestones (each with an acceptance test)

| # | Milestone | Done when… |
|---|---|---|
| M0 | Docker image and acados build | minimal_example_ocp.py exits with 0 in CI |
| M1 | Toy predictive safety filter | 10⁴ random starting states → no violations in 200 steps; inputs that are already safe pass through unchanged (to within 1e-6) |
| M2 | Bicycle model and TUMFTM loader | RK4 matches solve_ivp to < 1e-6; widths match the CSV |
| M3 | Reproduce the Wabersich–Zeilinger pendulum 2 | Unsafe policy violates; filtered version: 0 violations over 200 seeds |
| M4 | Evaluation harness | Same seeds → identical Parquet hashes |
| M5 | RL driver | Unfiltered violations ≥ 20 % and progress above baseline (estimates) |
| M6 | Ensemble | Coverage table and out-of-distribution AUROC reported |
| M7 | Uncertainty tightening (L2/L3) | Fewer out-of-distribution violations than nominal (McNemar p < 0.05); intervention cost reported |
| M8 | Latency and estimator tightening | 0 violations in ≥ 299 episodes with injected delay |
| M9 | CBF-QP and tube baselines | Same harness, same seeds |
| M10 | Packaging and docs | Wheel installs in a clean container; docs and Colab build |
| M11 | ROS 2 node | Launch test passes; watchdog publishes zero velocity within 100 ms of stale odometry |
| M12 | Final experiments and video | Results table generated from logs; video ≤ 90 s |

## 9. Repository and packaging

```text
safefilter/  pyproject.toml (hatchling; extras: learn, rl, viz, dev, docs)
├ src/safefilter/{filter,config,monitor,logging}.py
│  models/  constraints/  solvers/acados_backend.py  tightening/
│  learn/ (torch only)  baselines/{cbf_qp,tube_mpc}.py  envs/ (gymnasium only)
├ tests/{unit,property,regression}/ + fixtures/*.npz
├ examples/  experiments/{configs,slurm,run_mc.py,report.py}
├ ros2/safefilter_ros/ (ament_python; launch/, params/)
├ docker/  docs/ (mkdocs.yml, built with Zensical)  notebooks/colab_tutorial.ipynb
└ .github/workflows/{ci,docker,docs,release}.yml
```

- CI. Run ruff, mypy and pytest (with Hypothesis property tests) on Python 3.10–3.12 via uv. A Docker job runs the acados-dependent tests. A nightly 200-episode regression compares results against stored metrics.
- Releases. Semantic versioning; a v* tag builds the wheel and publishes it.
- Licence: Apache-2.0. It includes a patent grant and matches the ROS ecosystem (Nav2 files carry Apache-2.0 headers 14). Download the LGPL track data rather than relicensing it.

## 10. Demo plan

90-second video:

- 0–10 s: the problem.
- 10–25 s: the unfiltered RL driver leaves the track.
- 25–45 s: same seed with the filter, with intervention bars.
- 45–60 s: low friction (μ = 0.6), where the nominal filter fails and the tightened one holds, with the tube drawn.
- 60–75 s: solve-time distribution against the deadline.
- 75–90 s: Nav2 intervention.

README GIF. 8 s of unfiltered vs filtered side by side.

Minimum results table. For each method: violation rate (with confidence interval), mean intervention, lap-time loss, p99 solve time, fallback rate.

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Solver failures with RTI | Residual check, deadline, backup tail, log the failure reason |
| Computing the terminal set | Use a low-speed set verified by sampling 2; cut scope to the kinematic model |
| Gaps in recursive feasibility | Shrinking horizon; claims table in §5.4 |
| Over-conservatism | Tighten in stages, report the intervention cost, tighten only part of the horizon as Hewing did 1 |
| Overconfident ensemble | Certainty gate, β-NLL, out-of-distribution AUROC check |
| Latency jitter | Use a local delay bound, not the worst case 5 |
| Inconsistent estimator | Test with ×{0.5, 1, 2} covariance scaling |
| Unstable RL training | Multiple seeds, keep checkpoints |
| Fragile Docker/acados build | Pin acados and CasADi versions together 13; let CI build the image |
| ROS timing | Watchdog on receipt time; Collision Monitor as last line |
| Scope creep | Fallback scope: kinematic model + nominal filter + L2 tightening + Nav2 node |

## 12. Compute estimate (all estimates)

| Stage | Laptop, 8 GB RTX | 48 GB workstation | CLAIX | Colab / Brev |
|---|---|---|---|---|
| Development and tests | primary | ✓ | – | – |
| Monte Carlo (CPU-bound) | ~19 h on 8 cores | ~9 h on 16 cores | Final sweeps as array jobs | no |
| Ensemble training | < 1 h | minutes | – | ✓ |
| SAC, 5 seeds | about a day | parallel | ✓ | burst |

The Monte Carlo figure assumes 90k episodes × 2,000 steps × 3 ms ≈ 150 CPU-hours. Use one solver per process with unique names 13. GPUs only help with training.

## 13. Reading list (in order)

- Rawlings, Mayne & Diehl 12. Learn terminal ingredients and why recursive feasibility holds.
- Mayne et al., 2005 11. Learn tubes and ancillary feedback.
- Mayne et al., 2006 10. Learn how estimation error enters a tube.
- Ames et al., 2019 (seen via a reference list) 2. Learn CBF-QP and its feasibility issues.
- Gurriet et al., 2020 9. Learn safety from a backup controller.
- Wabersich & Zeilinger, 2021 2. Learn Algorithm 1 and how to tune ρ and ε.
- Tearle et al., 2021 8. Learn the racing-specific safe set.
- Hewing et al., cautious GP-MPC 1. Learn tightening based on probabilistic reachable sets.
- Chua et al., PETS 7, then Seitzer et al., β-NLL 6. Learn how ensembles separate noise from model uncertainty, and the training pitfalls.
- Kalaria et al. 5. Learn delay handling.
- UPSi 4. Learn the certainty constraint and the gap between its theory and its practical version.
- A Decade of Learning-Based Control 3. A map of the field.

## 14. Interview preparation

- Why a predictive safety filter instead of a CBF? A PSF doesn't need a hand-built barrier function: the safe set is defined implicitly by the optimisation, at the price of solving an online problem 2.
- What is actually guaranteed? For the nominal filter: recursive feasibility, given an exact model and an invariant terminal set. Everything learned or heuristic is backed by empirical evidence with confidence bounds.
- What happens if the problem is infeasible? Shifted tail → terminal controller → stop, and every switch is logged.
- Is the ensemble calibrated? Only as far as the coverage tests show. Model uncertainty is used as a gate, not as a probability.
- Why compute the tube outside the solver? It keeps the problem structure fixed and real-time, as Hewing et al. showed 1.
- How do you handle latency? Predict the state forward over a measured delay bound and add a margin only for the remaining error.
- What if the EKF is overconfident? Run covariance-scaling stress tests; a hard guarantee needs bounded error sets.
- How many runs do you need? With zero violations, 299 episodes support "below 1 %" at 95 % confidence.
- What are the risks of RTI? It runs one Newton-type iteration per step, so check residuals and fall back on failure.
- How would you move to hardware? Same core with a ROS 2 node. Re-measure latency and covariance, and start with conservative margins.

Not verified in this session:

- licences for acados, CasADi, SB3 and safe-control-gym
- the current Gymnasium version
- exact acados option strings
- the ROS Docker image tag
- Jazzy's default for stamped velocity commands
- CLAIX Apptainer policy
- every numeric starting value marked as an estimate
