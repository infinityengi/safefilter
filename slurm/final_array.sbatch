#!/usr/bin/env bash
#SBATCH --job-name=safefilter-final
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-%A_%a.out

set -euo pipefail

: "${SAFEFILTER_SIF:?Set SAFEFILTER_SIF to the shared SIF path}"
: "${SLURM_ARRAY_JOB_ID:?Submit with sbatch --array}"
: "${SLURM_ARRAY_TASK_ID:?Submit with sbatch --array}"
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
repo=$(pwd -P)

threads=OMP_NUM_THREADS=1,OMP_THREAD_LIMIT=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1
threads+=,BLIS_NUM_THREADS=1,NUMEXPR_NUM_THREADS=1,VECLIB_MAXIMUM_THREADS=1
exec apptainer exec --cleanenv --bind "$repo:/ws/safefilter" --pwd /ws/safefilter \
    --env "$threads,CMAKE_BUILD_PARALLEL_LEVEL=1,CUDA_VISIBLE_DEVICES=,LD_LIBRARY_PATH=/opt/acados/lib" \
    "$SAFEFILTER_SIF" /opt/venv/bin/python -m slurm.sweep run \
    "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" "$@"
