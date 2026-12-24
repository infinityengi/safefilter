# Final sweep on CLAIX

Build on a machine with Docker and Apptainer, from the checkout you will run:

```bash
make docker-build
bash slurm/build_sif.sh safefilter.sif
sha256sum safefilter.sif
```

The script derives the image from `safefilter:dev`, adding CPU PyTorch and Stable-Baselines3
for the frozen SAC driver. Save the SIF checksum with the run and verify it after copying
the image to CLAIX. Use a shared filesystem for the SIF and checkout, with the same commit
and the track CSV, policy checkpoint and ensemble weights referenced by the experiment.
Load Apptainer according to the cluster's current instructions; no Docker is needed there.

## Submit

Run from the checkout root. Set `CLAIX_ACCOUNT`, `CLAIX_PARTITION` and `SAFEFILTER_SIF`
(an absolute path on the shared filesystem) in your shell. Set a site-appropriate wall
time via `sbatch` as needed, and leave `--mem` unset on `c23ms` for 1:1 CPU billing.
Multi-suite experiments such as `final` require selecting one suite via
`experiment.suite=<spielberg|hockenheim|shock|covariance_misscaling>`; keep `MaxSubmit` in
mind when sizing blocks or submitting suites sequentially.

```bash
export SAFEFILTER_SIF
sweep=(final 10 experiment.suite=spielberg)  # Hydra experiment, block size, overrides
n=$(apptainer exec --cleanenv --no-home --bind "$PWD:/ws/safefilter" --pwd /ws/safefilter \
    "$SAFEFILTER_SIF" /opt/venv/bin/python -m slurm.sweep count "${sweep[@]}") &&
sbatch --account="${CLAIX_ACCOUNT:?}" --partition="${CLAIX_PARTITION:?}" \
    --array="0-$((n - 1))" slurm/final_array.sbatch "${sweep[@]}"
```

Tasks are indexed in variant-major order, with blocks starting at zero. Each task runs
one process on one CPU, with one thread per solver and task-specific acados names. Block
masters are derived from the configured master and block index; every variant uses the
same seed stream, including when a task is resubmitted. These are not the seeds from an
unsharded `run_mc.py` invocation. Keep the checkout, sweep arguments and block size
unchanged when resubmitting individual task indices.

A successful task publishes `runs/final/<variant>/block_<k>` without overwriting existing
blocks. An interrupted or errored task leaves its partial artifacts in a hidden staging
directory alongside the blocks; the merge ignores those directories. Resubmit incomplete
indices with the same arguments. Episodes that record violations or solver failures are
results, not grounds for excluding a seed.

## Merge

After all tasks finish, run from the same checkout with the same sweep arguments:

```bash
uv run --extra bench python -m slurm.merge_blocks runs/final_merged "${sweep[@]}"
```

The merge refuses unexpected, missing or duplicate episode seeds per variant before
publishing any merged run. It preserves the episode and timing Parquets and their original
manifests, renumbered in seed-plan order as `<variant>/episode_NNNN.*` for downstream
benchmark analysis. Keep the original blocks and use a new destination for each merge.

## Historical archive recovery

Before attempting a replay, transfer the original raw/merged episode and timing
Parquets and manifests from the documented CLAIX backup, together with the job
arguments (including overrides and block size), source revision and any dirty
changes, lockfile, track CSVs, policy, ensemble, and environment audit. For
ensemble evaluation also transfer the training manifest and original data splits.
Keep these in a separate archive directory and verify the recorded checksums
before using them. `RunManifest.capture` identifies the checkout and lockfile
at capture time; a dirty flag does not recover the diff, and a track path does not
identify the file contents. Never recapture missing manifests from the current
checkout as a substitute.

Replay using the original `seeds.episode` values plus paired passing controls.
Episode filenames are indices, and the array and serial seed streams differ.
If the originals are unavailable or the frozen baseline cannot be matched, stop
the replay and leave all historical claims labeled as reported, not reproduced.
