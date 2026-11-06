#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source hpc/site.sh
mkdir -p logs
GRES=()
if [ "${GPUS:-1}" != "0" ]; then GRES=(--gres="gpu:${GPUS:-1}"); fi
sbatch "${SBATCH_SITE[@]}" "${GRES[@]}" --time="${TIME:-12:00:00}" \
  --export=ALL,CMD="${1:?usage: bash hpc/submit_gpu.sh \"<rona-outlets command>\"}",CONFIG="${CONFIG:-config/default.toml}" \
  hpc/gpu.sbatch
