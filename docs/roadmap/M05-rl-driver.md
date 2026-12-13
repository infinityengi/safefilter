# M5 — Unsafe RL driver (SAC)

**Goal:** an aggressive, competent SAC policy on Spielberg that violates track limits often
without the filter. It is the adversary for every later experiment.

**Prerequisites:** M2, M4.
**Context:** spec §9 (SAC setup and checks), §12 (budget alternatives).

## Files
`benchmarks/train_sac.py`, `configs/policy/sac.yaml`, `src/safefilter/sim/racing_env.py`
(reward terms), `tests/integration/test_sac_smoke.py` (`@pytest.mark.rl`).

## Agent gate
```bash
uv run --extra rl --extra bench python benchmarks/train_sac.py total_timesteps=20000 seed=0   # smoke, CPU
uv run --extra rl --extra bench pytest -m rl
```
- training runs end to end, saves a checkpoint and a manifest; evaluation script loads it
- reward is finite and progress increases over the smoke run

## Evidence gate (workstation)
```bash
uv run --extra rl --extra bench python benchmarks/train_sac.py -m seed=0,1,2 total_timesteps=500000
uv run --extra rl --extra bench python benchmarks/run_mc.py experiment=unfiltered_sac
```
- unfiltered violations **≥ 20 %** of episodes (guide gate); aim for **> 80 %** (build plan)
- progress per lap above the overspeed Pure Pursuit baseline
- violations cluster at corner entries (figure); no spinning/reversing exploits
- checkpoints frozen and hashed into `runs/policies/` (+ evidence log line in STATUS.md)

Agent sets `awaiting-compute`; user sets `done`.

## Out of scope
PPO as the main driver (optional extra planner after M12; spec §1.3). The scripted
aggressive planner is the overspeed Pure Pursuit from M4. Keep it as the second unsafe planner.

## Pitfalls
- Do not terminate episodes on mild excursions during training (the policy learns to be
  timid). Only the evaluation counts violations.
- If the policy is not adversarial enough: lower the off-track penalty, raise speed reward,
  or move toward the guide's 1–3M steps × 5 seeds.
