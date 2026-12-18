#!/usr/bin/env bash
#SBATCH --job-name=safefilter-final
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-%A_%a.out

set -euo pipefail
module purge 2>/dev/null || true

: "${SAFEFILTER_SIF:?Set SAFEFILTER_SIF to the shared SIF path}"
: "${SLURM_ARRAY_JOB_ID:?Submit with sbatch --array}"
: "${SLURM_ARRAY_TASK_ID:?Submit with sbatch --array}"
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
repo=$(pwd -P)

threads=OMP_NUM_THREADS=1,OMP_THREAD_LIMIT=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1
threads+=,BLIS_NUM_THREADS=1,NUMEXPR_NUM_THREADS=1,VECLIB_MAXIMUM_THREADS=1
env_vars="$threads,CMAKE_BUILD_PARALLEL_LEVEL=1,CUDA_VISIBLE_DEVICES="
env_vars+=",LD_LIBRARY_PATH=/opt/acados/lib,ACADOS_SOURCE_DIR=/opt/acados"
env_vars+=",MPLBACKEND=Agg,MPLCONFIGDIR=/tmp/mpl"
exec apptainer exec --cleanenv --no-home --bind "$repo:/ws/safefilter" --pwd /ws/safefilter \
    --env "$env_vars" \
    "$SAFEFILTER_SIF" /opt/venv/bin/python -m slurm.sweep run \
    "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" "$@"
