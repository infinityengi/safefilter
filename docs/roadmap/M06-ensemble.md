# M6 — Residual probabilistic ensemble + calibration

**Goal:** a calibrated 5-member residual ensemble with fast NumPy inference and the UPSi
certainty measure.

**Prerequisites:** M2, M4.
**Context:** spec §6 (complete recipe), §12 (net size, calibration alternatives).

## Files
- `src/safefilter/learn/{dataset.py,ensemble.py,train.py}`: torch only here
- `src/safefilter/uncertainty/{ensemble_numpy.py,certainty.py,calibration.py}`: no torch;
  loads stacked `.npz` weights; batched over horizon nodes
- `benchmarks/{collect_data.py,train_ensemble.py}`, `configs/ensemble/*.yaml`
- tests: NumPy vs torch inference equality (`@pytest.mark.learn`), certainty in [0, 1],
  calibration on synthetic Gaussian data, inference timing

## Agent gate
```bash
uv run --extra learn --extra bench python benchmarks/collect_data.py n_transitions=20000
uv run --extra learn --extra bench python benchmarks/train_ensemble.py epochs=5
uv run --extra learn pytest -m learn tests/unit
```
- [x] Collected 20,000 transitions and completed 5 training epochs; all 4 learning tests passed.
- [x] NumPy inference matches torch within 1e-5: maximum absolute error 8.673617379884035e-18
  across 5 members and 31 nodes.
- [x] Synthetic marginal coverage hits 95 % ± 1.5 %: 94.975 %, 95.075 %, and 94.865 %.
- [x] Batched inference over the horizon **< 1.2 ms**: 0.342644 ms median with 1 thread.
- [x] `make verify` passed: 222 passed, 36 skipped.

## Evidence gate (workstation)
Pending: full data (60k–90k train + 15k–22.5k calibration, split by episode), 80 epochs,
and `benchmarks/eval_ensemble.py`:
- held-out 95 % coverage within **93.5–96.5 %** (per dimension, Bonferroni)
- coverage table + reliability plot + **OOD AUROC** (Hockenheim, Nürburgring, μ = 0.5)
- certainty drops **> 40 %** on the wet patch
- if AUROC < ~0.7 (estimate): record it and do not use the spread to relax constraints

The evaluator checks that wet rows carry `regime=wet` and positive friction below
the default nominal plant friction. These labels do not establish trajectory
provenance. It also checks episode IDs across splits and the training manifest
hashes for train and calibration data; independently collected files still need
provenance review. Calibration uses transition-level samples from episodes, so
episode-wise split separation alone does not establish independent calibration
samples or a coverage guarantee for correlated trajectories. Original data and
manifests are needed to verify the historical evidence gate.

## Pitfalls
Train on ground-truth simulator states (not EKF estimates). Never put calibration or OOD
episodes into training. Pin `torch` threads in timing tests.
