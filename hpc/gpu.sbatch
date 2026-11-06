#!/usr/bin/env bash
#SBATCH --job-name=rona-gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/gpu-%j.out
set -euo pipefail
REPO="${REPO:-$SLURM_SUBMIT_DIR}"
cd "$REPO"
CONFIG="${CONFIG:-config/default.toml}"
CONDA="${CONDA:-$HOME/miniconda3}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
echo "$(date '+%F %T') $(hostname): rona-outlets ${CMD:?set CMD} --config $CONFIG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$CONDA/envs/rona/bin/python" -m rona_outlets $CMD --config "$CONFIG"
echo "$(date '+%F %T') done"
