#!/usr/bin/env bash
# Job script for scripts/bertopic_ablation.py. Partition, account, GPU, memory and time are given at submission, e.g.
#   source hpc/site.sh
#   sbatch "${SBATCH_SITE[@]}" --cpus-per-task=16 --mem=64G --time=12:00:00 \
#     --export=ALL,ARGS="fit --model bge_m3 --data a" hpc/ablation.sbatch
#SBATCH --job-name=rona-ablation
#SBATCH --output=logs/ablation-%j.out
set -euo pipefail
REPO="${REPO:-$SLURM_SUBMIT_DIR}"
cd "$REPO"
CONFIG="${CONFIG:-config/default.toml}"
CONDA="${CONDA:-$HOME/miniconda3}"
ENV="${ENV:-rona}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
echo "$(date '+%F %T') $(hostname): bertopic_ablation.py --config $CONFIG ${ARGS:?set ARGS}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
"$CONDA/envs/$ENV/bin/python" scripts/bertopic_ablation.py --config "$CONFIG" $ARGS
echo "$(date '+%F %T') done"
