#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source hpc/site.sh
GPUS="${GPUS:-1}"
TIME="${TIME:-24:00:00}"
export CONFIG="${CONFIG:-config/default.toml}"
RONA_PY="${CONDA:-$HOME/miniconda3}/envs/rona/bin/python"
mkdir -p logs

RUN_JSON=$("$RONA_PY" -c "from rona_outlets.annotation.scope import RunFolder; from rona_outlets.config import load_settings; print(RunFolder.of(load_settings('$CONFIG')).run_json)")
if [ ! -f "$RUN_JSON" ]; then
  echo "no annotation plan yet ($RUN_JSON). Make it here: it needs only data/articles.csv:"
  echo "  $RONA_PY -m rona_outlets annotate plan"; exit 1
fi

if [ "${1:-}" = "--pilot" ]; then
  sbatch "${SBATCH_SITE[@]}" --gres="gpu:$GPUS" --time=02:00:00 \
    --export=ALL,LIMIT="${LIMIT:-200}",SHARDS=1 hpc/annotate.sbatch
  echo "pilot submitted; follow it with: tail -f logs/annotate-*.out   then: python -m rona_outlets annotate status"
  exit 0
fi

N="${1:?usage: bash hpc/submit.sh N | --pilot}"
ARRAY="0-$((N - 1))${MAX_PARALLEL:+%$MAX_PARALLEL}"
sbatch "${SBATCH_SITE[@]}" --gres="gpu:$GPUS" --time="$TIME" --array="$ARRAY" \
  --export=ALL,SHARDS="$N" hpc/annotate.sbatch
echo "$N shards submitted; progress: python -m rona_outlets annotate status   (squeue -u \$USER for the jobs)"
