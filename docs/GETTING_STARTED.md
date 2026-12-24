# Getting started

This guide explains how to set up `safefilter`, run the test suites on the host and in Docker, and reproduce the benchmark experiments.

## 1. Where things stand

- **Research preview (`v0.1.0`):** `SafetyFilter`, the `acados` and CasADi backends, racing simulation, learning components, baselines and ROS 2 node are implemented. Historical results, emergency behavior and release gates still require the verification described in the roadmap.
- **Design & roadmap:** [`design/spec.md`](design/spec.md) (specification), [`design/decisions.md`](design/decisions.md) (design log), [`roadmap/STATUS.md`](roadmap/STATUS.md) (milestone cards), and [`results.md`](results.md) (CLAIX-23 evaluation tables).

## 2. Prerequisites

| Tool | Why | Check |
|---|---|---|
| Docker | `acados` v0.6.1 and ROS 2 Jazzy live inside the container images | `docker run --rm hello-world` |
| `uv` | Fast host loop (Python 3.11) | `uv --version` |
| `make`, `git` | Build and verification entry points | `make help` |

16 GB of RAM is sufficient for local development and smoke runs. Training (`M5`, `M6`) and full Monte Carlo sweeps (`M7`, `M8`, `M12`) are CPU-bound and suited for multi-core workstations or Slurm clusters (see §5).

## 3. First-time setup (fresh clone)

```bash
git clone https://github.com/infinityengi/safefilter.git
cd safefilter
make docker-build          # compiles acados v0.6.1 (takes several minutes once, then cached)
make m0-check              # acados minimal example + integration check
make verify                # full gate in Docker (ruff + mypy + all tests incl. acados)
uv sync --extra dev        # host environment (CasADi backend, no acados)
make verify-host           # fast host gate (acados tests skipped)
uv run pre-commit install  # optional: ruff checks on commit
```

## 4. Daily development loop

1. `make verify-host` while editing Python code on the host (ruff, mypy, and host tests).
2. `make verify` before committing changes that touch solver backends or `acados` integration.
3. `make test ARGS="tests/unit/test_ekf.py"` to run targeted tests inside Docker.
4. `make docs` (with `uv sync --extra docs`) to build the documentation site locally.
5. After editing dependencies in `pyproject.toml`: run `uv lock`, `uv sync --extra dev`, and `make docker-build`.

## 5. Running experiments & compute routing

`safefilter` is **CPU-bound**: `acados` solves, the 500 Hz Fiala plant, SAC environment steps, and Monte Carlo episodes all execute on CPU cores, and the networks are small (SAC MLP 256×256, ensemble 5 × 2×64).

- **Local smoke runs** (after `make docker-build`, from the repository root):
  ```bash
  # First racing run: no trained checkpoint required.
  make bench ARGS='benchmarks/run_mc.py experiment=final_smoke experiment.variants=[B0_no_filter,B2_nominal_psf]'

  # Pendulum reproduction:
  make bench ARGS="examples/pendulum_psf.py"
  ```
  The racing run uses a synthetic circle if Spielberg is absent. Check
  `runs/final_smoke/<variant>/smoke_summary.json` for two episodes and 16 steps
  per variant, with zero solver failures for `B2_nominal_psf`.
  It verifies wiring only, not safety or benchmark performance.
- **Ensemble-backed suites:** `m7_smoke` and the full `final_smoke` require
  `runs/ensemble/residual/weights.npz`. Restore the trained weights and their
  `weights.sha256` sidecar from a trusted source, or build a new ensemble using
  the data collection and training commands in [M6](roadmap/M06-ensemble.md).
  Data collection requires track CSVs; `python benchmarks/fetch_tracks.py`
  downloads and verifies them. Training requires the `learn` and `bench`
  extras and takes longer than the artifact-free smoke run.
  Before running any variant in a weighted suite, the runner rejects missing or
  invalid weights and any mismatch with the adjacent `weights.sha256`. If only
  the sidecar is missing, it warns and records the computed digest in the run
  manifest. Before an evidence run, compare the output of
  `sha256sum runs/ensemble/residual/weights.npz` with a trusted manifest; a
  matching sidecar alone does not establish provenance. A newly trained model
  is not the historical model reported in [results](results.md). The runner
  never substitutes synthetic weights, and integration test fixtures are not
  evidence-run artifacts.
- **Workstation / cluster sweeps:**
  - Single-machine parallel runs: launch one Docker container per seed or suite (`dev`, `bench`, `rl`, `learn` extras).
  - Slurm / Apptainer clusters: see [`slurm/README.md`](https://github.com/infinityengi/safefilter/blob/main/slurm/README.md) for `build_sif.sh`, `final_array.sbatch`, `sweep.py`, and `merge_blocks.py`.
- **Experiment tracking:** every `run_mc.py` run writes a `RunManifest` (git SHA, config, seeds, package versions) and deterministic Parquet step logs under `runs/`.
- **Interactive tutorial:** `notebooks/01_safety_filter_from_scratch.ipynb` runs on the CasADi backend (Colab-compatible, no `acados` needed).

## 6. Create a smoke-test replay

With the development Docker image built, run this from a fresh clone without
downloaded track CSVs to reproduce the synthetic-circle replay. Use a new
output directory to avoid overwriting existing results.

```bash
make bench ARGS='benchmarks/run_mc.py experiment=final_smoke experiment.variants=[B0_no_filter,B2_nominal_psf] experiment.episodes=1 experiment.max_steps=150 output_root=runs/readme_demo'
make bench ARGS='benchmarks/summarize_runs.py runs/readme_demo/final_smoke'
make bench ARGS='benchmarks/make_media.py runs/readme_demo/final_smoke --out-dir runs/readme_demo/media --filtered B2_nominal_psf --corner-start-m 0 --corner-end-m 40'
```

The generated `hero.gif` and `violations_vs_interventions.svg` use the logged
trajectories and outcomes. One short paired run is illustrative, not evidence
of relative safety. Existing track CSVs change the track used by the demo.

For a recorded Gazebo trial, use a ROS 2 Jazzy environment with `rosbag2_py`,
the MCAP plugin, matplotlib and Pillow installed:

```bash
python benchmarks/make_ros_media.py /path/to/trial/bag runs/gazebo_replay.gif
```

The replay plots recorded odometry and the local costmap in their shared frame.
It is a visualization, not a measurement of collision clearance or safety.

## 7. Deliverables

See [`design/spec.md` §16](design/spec.md#16-presentation-deliverables-m12-minimum-demo-from-m7) for the full portfolio deliverables list (figures, animations, report, slides, video, and docs site). All diagrams in `docs/assets/` are hand-written or matplotlib-generated SVGs/GIFs (no Mermaid).

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `acados_template not installed` on the host | Expected: `acados` tests run inside Docker via `make verify` / `make test` |
| Docker test fails after adding a dependency | Rebuild the image with `make docker-build` |
| Permission denied inside the container | Write outputs to `tmp_path` or `build/`; `/opt` is read-only by design |
| `launch_testing` import error on `make verify-host` | Clear ROS 2 `PYTHONPATH` from your shell (`PYTHONPATH="" make verify-host`) |
