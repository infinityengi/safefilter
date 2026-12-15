#!/usr/bin/env bash
set -euo pipefail

output=${1:-safefilter.sif}
if [[ -e "$output" ]]; then
    printf 'SIF output must not already exist: %s\n' "$output" >&2
    exit 1
fi

# The dev image has Gymnasium but not the frozen SAC driver's dependencies.
docker build --tag safefilter:claix - <<'DOCKERFILE'
FROM safefilter:dev
USER root
RUN uv pip install --python /opt/venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch \
    && uv pip install --python /opt/venv/bin/python 'stable-baselines3>=2.4'
USER 1000
DOCKERFILE

apptainer build "$output" docker-daemon:safefilter:claix
