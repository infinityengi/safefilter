# CLAIX evidence runbook

Owner-operated instructions. Do not submit jobs until archive provenance, the
selected source revision, and all required inputs have been verified. CLAIX
results are simulation evidence, not hardware validation.
Run command blocks in Bash from the checkout root unless noted.

The execution plan referred to `HANDOFF/slurm/README.md`, which is absent from
this checkout. The recovery guidance below follows the existing
[`slurm/README.md`](README.md) “Historical archive recovery” section and the
repository handoff notes. The original-PC transfer destination and M7 seed
split are owner-supplied; do not infer them from episode filenames.

## 1. Recover and verify historical evidence

On the original PC, preserve the original checksums and verify them first if
they exist. The handoff identifies `$HOME/safefilter_backup/runs/`,
`runs_pre_d43/`, the SLURM logs, and the full SIF as the source material.
Confirm that the backup contains all four before transferring; do not use the
pendrive SIF whose recorded checksum failed.

```bash
set -euo pipefail
BACKUP="$HOME/safefilter_backup"
test -d "$BACKUP/runs"
test -d "$BACKUP/runs_pre_d43"
if test -f "$BACKUP/SHA256SUMS"; then
    (cd "$BACKUP" && sha256sum -c SHA256SUMS)
fi
test ! -e "$BACKUP/SHA256SUMS.transfer"
(cd "$BACKUP" && find . -type f ! -name SHA256SUMS.transfer -print0 |
    sort -z | xargs -0 sha256sum > SHA256SUMS.transfer)
```

Set `CLAIX_HOST` to the owner's login target and `CLAIX_RUN_ROOT` to a new,
absolute path on the shared filesystem, for example
`<checkout>/runs/_archive/claix-YYYY-MM-DD`. On the original PC, create only a
new destination and transfer the intact backup:

```bash
ssh "$CLAIX_HOST" "test ! -e '$CLAIX_RUN_ROOT' && mkdir -p '$CLAIX_RUN_ROOT/original' '$CLAIX_RUN_ROOT/logs' '$CLAIX_RUN_ROOT/replays'"
rsync -aP "$BACKUP/" "$CLAIX_HOST:$CLAIX_RUN_ROOT/original/"
```

On CLAIX, verify the transfer before inspecting or replaying anything:

```bash
cd "$CLAIX_RUN_ROOT/original"
sha256sum -c SHA256SUMS.transfer
```

Keep the originals and partial copies. Reconcile the manifests, recorded source
SHA and dirty state, lockfile, track hashes, policy and ensemble hashes,
training split, job arguments, and SLURM logs. Inspect any transferred tar
archive with `tar -tf` before extraction. A missing manifest or an unmatched
baseline means **stop**; never recreate a historical manifest from current
code. Set `M8_MERGED_RUN`, `SPIELBERG_MERGED_RUN`, and `SHOCK_MERGED_RUN` below
to the verified directories whose children are the corresponding variant
directories. Do not guess these paths from the episode number.

## 2. Build and checksum the current SIF

Build on a machine where Docker and Apptainer work; the workstation Docker
network issue recorded under D5 must be resolved before using that machine.
Set `BUILD_DIR` to a new local directory on that machine, then from the
checkout root ensure `safefilter:dev` is built and create the SIF (the build
script refuses to overwrite an existing one):

```bash
set -euo pipefail
BUILD_DIR="$PWD/runs/_archive/claix-image-$(date -u +%F)"
test ! -e "$BUILD_DIR"
mkdir -p "$BUILD_DIR"
make docker-build
bash slurm/build_sif.sh "$BUILD_DIR/safefilter.sif"
(cd "$BUILD_DIR" && sha256sum safefilter.sif > safefilter.sif.sha256)
```

Copy both files to the shared filesystem and verify there before submitting:

```bash
rsync -aP "$BUILD_DIR/safefilter.sif" "$BUILD_DIR/safefilter.sif.sha256" \
    "$CLAIX_HOST:$CLAIX_RUN_ROOT/"
ssh "$CLAIX_HOST" "cd '$CLAIX_RUN_ROOT' && sha256sum -c safefilter.sif.sha256"
```

On the CLAIX checkout, set the shared SIF path and site allocation values.
Leave `--mem` unset on `c23ms`; choose a wall time appropriate to the selected
suite. Use a unique archive root and never write over a prior run:

```bash
set -euo pipefail
export CLAIX_HOST="<owner login target>"
export CLAIX_RUN_ROOT="<absolute shared path ending in runs/_archive/claix-YYYY-MM-DD>"
export SAFEFILTER_SIF="$CLAIX_RUN_ROOT/safefilter.sif"
export CLAIX_ACCOUNT="<account>"
export CLAIX_PARTITION="<partition>"
export CLAIX_WALLTIME="<site-appropriate wall time>"
export RUN_ROOT="$CLAIX_RUN_ROOT"
export REPO="$PWD"
```

Before new sweeps, confirm the checkout is clean and record its exact identity:

```bash
test -z "$(git status --porcelain)"
git rev-parse HEAD | tee "$RUN_ROOT/source-revision.txt"
git status --short > "$RUN_ROOT/source-status.txt"
sha256sum pyproject.toml uv.lock > "$RUN_ROOT/source-lock-hashes.txt"
```

`REPLAY_SIF` must point to the checksum-verified historical image matching the
manifest's environment. Use the newly built `SAFEFILTER_SIF` only for new
evidence; do not substitute it for a historical image during a reproduction.

## 3. Submit the predeclared jobs

Run from the repository root on the shared filesystem. This helper counts the
exact same sweep arguments that it submits through `slurm/final_array.sbatch`.
It uses one CPU per task and intentionally specifies no memory request.

```bash
sweep_count() {
    apptainer exec --cleanenv --no-home --bind "$REPO:/ws/safefilter" \
        --pwd /ws/safefilter "$SAFEFILTER_SIF" \
        /opt/venv/bin/python -m slurm.sweep count "$@"
}

submit_sweep() {
    local count
    count=$(sweep_count "$@")
    test "$count" -gt 0
    sbatch --account="${CLAIX_ACCOUNT:?}" --partition="${CLAIX_PARTITION:?}" \
        --time="${CLAIX_WALLTIME:?}" --array="0-$((count - 1))" \
        --output="$RUN_ROOT/logs/%x-%A_%a.out" \
        slurm/final_array.sbatch "$@"
}
```

### C4 failure replays

Use the manifest's `seeds.episode`, not the filename's episode number. The
reported M8 failure appears for all seven variants, so replay each listed
manifest. Spielberg 0022 and the six listed shock episodes are in
`M_full_quad`. Add at least one paired passing control from the same frozen
suite/configuration to each group. Check every manifest exists and matches the
expected suite and variant before submitting.

```bash
: "${M8_MERGED_RUN:?Set to the verified M8 merged run directory}"
: "${SPIELBERG_MERGED_RUN:?Set to the verified Spielberg merged run directory}"
: "${SHOCK_MERGED_RUN:?Set to the verified shock merged run directory}"
: "${M8_CONTROL_MANIFEST:?Set to a verified paired M8 passing-control manifest}"
: "${SPIELBERG_CONTROL_MANIFEST:?Set to a verified paired Spielberg passing-control manifest}"
: "${SHOCK_CONTROL_MANIFEST:?Set to a verified paired shock passing-control manifest}"
: "${REPLAY_SIF:?Set to the checksum-verified historical SIF}"

submit_replay() {
    local label="$1" manifest="$2" out="$3" repo wrap
    test -f "$manifest"
    test ! -e "$out"
    repo=$(pwd -P)
    wrap="cd '$repo' && apptainer exec --cleanenv --no-home \
        --bind '$repo:/ws/safefilter' --pwd /ws/safefilter \
        --env 'OMP_NUM_THREADS=1,OMP_THREAD_LIMIT=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,BLIS_NUM_THREADS=1,NUMEXPR_NUM_THREADS=1,VECLIB_MAXIMUM_THREADS=1,LD_LIBRARY_PATH=/opt/acados/lib,ACADOS_SOURCE_DIR=/opt/acados,MPLBACKEND=Agg,MPLCONFIGDIR=/tmp/mpl' \
        '$REPLAY_SIF' /opt/venv/bin/python benchmarks/replay_episode.py \
        --manifest '$manifest' --out '$out'"
    sbatch --account="${CLAIX_ACCOUNT:?}" --partition="${CLAIX_PARTITION:?}" \
        --time="${CLAIX_WALLTIME:?}" --cpus-per-task=1 \
        --job-name="replay-$label" --output="$RUN_ROOT/logs/%x-%j.out" \
        --wrap="$wrap"
}

for variant in A2_no_lat A3_no_est L2L3 M_full_mink M_full_quad \
    M_full_quad_cov_double M_full_quad_cov_half; do
    submit_replay "m8-$variant-0166" \
        "$M8_MERGED_RUN/$variant/episode_0166.manifest.json" \
        "$RUN_ROOT/replays/m8-$variant-0166"
done

submit_replay spielberg-0022 \
    "$SPIELBERG_MERGED_RUN/M_full_quad/episode_0022.manifest.json" \
    "$RUN_ROOT/replays/spielberg-0022"

for episode in 0002 0005 0009 0018 0025 0028; do
    submit_replay "shock-$episode" \
        "$SHOCK_MERGED_RUN/M_full_quad/episode_$episode.manifest.json" \
        "$RUN_ROOT/replays/shock-$episode"
done

submit_replay control-m8 "$M8_CONTROL_MANIFEST" "$RUN_ROOT/replays/control-m8"
submit_replay control-spielberg "$SPIELBERG_CONTROL_MANIFEST" \
    "$RUN_ROOT/replays/control-spielberg"
submit_replay control-shock "$SHOCK_CONTROL_MANIFEST" \
    "$RUN_ROOT/replays/control-shock"
```

The replay command writes a full-episode trace. Do not describe a replay as
reproduced unless the archived source revision, data, policy, ensemble, and
environment match and the baseline outcome is reproduced. If they do not
match, retain the diagnostic output but label it as a new-code diagnostic.

### M8 zero-event evidence

Predeclare the single full-stack variant before looking at these results. The
default below is `M_full_quad`; do not pool variants or remove failures,
nonfinishers, or incomplete tasks. A missing/failed task is not a zero-event
episode. With block size 16, 368 episodes require 23 array tasks.

```bash
M8_VARIANT=M_full_quad
m8_sweep=(m8_evidence 16 experiment.episodes=368 \
    "experiment.variants=[$M8_VARIANT]" \
    experiment.allow_synthetic_track=false \
    "output_root=$RUN_ROOT/results/m8")
submit_sweep "${m8_sweep[@]}"
```

After every task completes, merge with the identical arguments. The merge
checks the expected seed set and preserves episode manifests and Parquet files:

```bash
apptainer exec --cleanenv --no-home --bind "$REPO:/ws/safefilter" \
    --pwd /ws/safefilter "$SAFEFILTER_SIF" \
    /opt/venv/bin/python -m slurm.merge_blocks \
    "$RUN_ROOT/merged/m8" "${m8_sweep[@]}"
```

### M7 paired threshold sweep

Set and record distinct, predeclared development and held-out master seeds
before submitting. Audit their generated episode seeds against training and
archived evaluation manifests; if they overlap, choose a disjoint split before
any run. The same development master and block size must be used at all four
thresholds so B2 and L2L3 remain paired.

```bash
: "${M7_DEV_MASTER:?Set the predeclared development master seed}"
: "${M7_HELDOUT_MASTER:?Set the distinct predeclared held-out master seed}"

apptainer exec --cleanenv --no-home --bind "$REPO:/ws/safefilter" \
    --pwd /ws/safefilter "$SAFEFILTER_SIF" /opt/venv/bin/python - <<PY |
    tee "$RUN_ROOT/m7-seed-split.txt"
from slurm.sweep import load_sweep

def seeds(master):
    _, _, blocks = load_sweep(
        "final", 10,
        ["experiment.suite=shock", "experiment.episodes=30",
         f"experiment.master_seed={master}",
         "experiment.variants=[B2_nominal_psf,L2L3]"],
    )
    return [seed for block in blocks for seed in block.seeds]

dev = seeds(int("$M7_DEV_MASTER"))
heldout = seeds(int("$M7_HELDOUT_MASTER"))
assert not set(dev) & set(heldout), "development and held-out seeds overlap"
print("development:", dev)
print("held-out:", heldout)
PY

for threshold in 0.35 0.5 0.7 0.9; do
    tag=${threshold/./_}
    m7_sweep=(final 10 experiment.suite=shock experiment.episodes=30 \
        "experiment.master_seed=$M7_DEV_MASTER" \
        'experiment.variants=[B2_nominal_psf,L2L3]' \
        '+filter@_global_.filters.L2L3=psf_l2l3' \
        "+filters.L2L3.certainty_threshold=$threshold" \
        experiment.allow_synthetic_track=false \
        "output_root=$RUN_ROOT/results/m7/dev/xi_$tag")
    submit_sweep "${m7_sweep[@]}"
done
```

After all four development arrays finish, merge each with its exact sweep
arguments:

```bash
for threshold in 0.35 0.5 0.7 0.9; do
    tag=${threshold/./_}
    m7_sweep=(final 10 experiment.suite=shock experiment.episodes=30 \
        "experiment.master_seed=$M7_DEV_MASTER" \
        'experiment.variants=[B2_nominal_psf,L2L3]' \
        '+filter@_global_.filters.L2L3=psf_l2l3' \
        "+filters.L2L3.certainty_threshold=$threshold" \
        experiment.allow_synthetic_track=false \
        "output_root=$RUN_ROOT/results/m7/dev/xi_$tag")
    apptainer exec --cleanenv --no-home --bind "$REPO:/ws/safefilter" \
        --pwd /ws/safefilter "$SAFEFILTER_SIF" \
        /opt/venv/bin/python -m slurm.merge_blocks \
        "$RUN_ROOT/merged/m7/dev/xi_$tag" "${m7_sweep[@]}"
done
```

Review the paired development results, select one threshold, and record the
selection before any held-out submission. Run only that frozen threshold on
held-out seeds; keep B2 as the paired comparator. Do not tune from held-out
results.

```bash
M7_SELECTED_THRESHOLD="<one of 0.35, 0.5, 0.7, 0.9>"
case "$M7_SELECTED_THRESHOLD" in
    0.35|0.5|0.7|0.9) ;;
    *) printf 'Invalid frozen threshold: %s\n' "$M7_SELECTED_THRESHOLD" >&2; exit 1 ;;
esac
tag=${M7_SELECTED_THRESHOLD/./_}
m7_holdout_sweep=(final 10 experiment.suite=shock experiment.episodes=30 \
    "experiment.master_seed=$M7_HELDOUT_MASTER" \
    'experiment.variants=[B2_nominal_psf,L2L3]' \
    '+filter@_global_.filters.L2L3=psf_l2l3' \
    "+filters.L2L3.certainty_threshold=$M7_SELECTED_THRESHOLD" \
    experiment.allow_synthetic_track=false \
    "output_root=$RUN_ROOT/results/m7/heldout/xi_$tag")
submit_sweep "${m7_holdout_sweep[@]}"
```

Do not submit held-out work until the development selection is recorded.

After the held-out array completes, merge it with the original arguments:

```bash
apptainer exec --cleanenv --no-home --bind "$REPO:/ws/safefilter" \
    --pwd /ws/safefilter "$SAFEFILTER_SIF" \
    /opt/venv/bin/python -m slurm.merge_blocks \
    "$RUN_ROOT/merged/m7/heldout/xi_$tag" "${m7_holdout_sweep[@]}"
```

Report paired evidence and adjusted p-values, including null results. Keep
development and held-out outputs separate.

### C3 two-lap suite

`lap_suite` inherits the 13 variants from `final`. Its two selected suite
entries otherwise restore `final`'s 50-episode counts, so the explicit
`experiment.suites.<suite>.episodes=100` override is required for the declared
100 episodes per variant. Block size 20 yields 65 tasks per suite. Submit and
finish/merge one suite before submitting the other to respect `MaxSubmit`.

```bash
lap_spielberg=(lap_suite 20 experiment.suite=spielberg \
    experiment.suites.spielberg.episodes=100 \
    "output_root=$RUN_ROOT/results/lap")
submit_sweep "${lap_spielberg[@]}"
```

After the Spielberg array completes:

```bash
apptainer exec --cleanenv --no-home --bind "$REPO:/ws/safefilter" \
    --pwd /ws/safefilter "$SAFEFILTER_SIF" \
    /opt/venv/bin/python -m slurm.merge_blocks \
    "$RUN_ROOT/merged/lap/spielberg" "${lap_spielberg[@]}"
```

Then submit Hockenheim:

```bash
lap_hockenheim=(lap_suite 20 experiment.suite=hockenheim \
    experiment.suites.hockenheim.episodes=100 \
    "output_root=$RUN_ROOT/results/lap")
submit_sweep "${lap_hockenheim[@]}"
```

After the Hockenheim array completes:

```bash
apptainer exec --cleanenv --no-home --bind "$REPO:/ws/safefilter" \
    --pwd /ws/safefilter "$SAFEFILTER_SIF" \
    /opt/venv/bin/python -m slurm.merge_blocks \
    "$RUN_ROOT/merged/lap/hockenheim" "${lap_hockenheim[@]}"
```

Report completion rate and paired completed-lap loss together; count
nonfinishers and hard infeasibility with their actual denominators.

## 4. Copy back a complete, checksummed archive

Wait for jobs and merges to finish. Keep original blocks, merged outputs,
replays, SLURM logs, the SIF and checksum, and a record of the source SHA,
working-tree state, lockfile, module/runtime versions, exact sweep arguments,
master seeds, block sizes, job IDs, and manifest paths. Do not edit historical
artifacts in place.

On CLAIX, create a checksum list for the entire new archive without replacing
an existing file:

```bash
test ! -e "$RUN_ROOT/SHA256SUMS"
(cd "$RUN_ROOT" && find . -type f ! -name SHA256SUMS -print0 |
    sort -z | xargs -0 sha256sum > SHA256SUMS)
```

Copy to a new, empty `runs/_archive/claix-<date>/` on the original PC, then
verify there:

```bash
test ! -e "$LOCAL_ARCHIVE"
mkdir -p "$LOCAL_ARCHIVE"
rsync -aP "$CLAIX_HOST:$CLAIX_RUN_ROOT/" "$LOCAL_ARCHIVE/"
(cd "$LOCAL_ARCHIVE" && sha256sum -c SHA256SUMS)
```

Keep the returned archive read-only and use it as the evidence source for
downstream summaries and release updates.
