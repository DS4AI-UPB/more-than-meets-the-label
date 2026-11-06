#!/usr/bin/env bash
#SBATCH --job-name=rona-annotate
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@900
#SBATCH --output=logs/annotate-%A_%a.out
set -euo pipefail

REPO="${REPO:-$SLURM_SUBMIT_DIR}"
cd "$REPO"
mkdir -p logs
CONFIG="${CONFIG:-config/default.toml}"
CONDA="${CONDA:-$HOME/miniconda3}"
RONA_PY="$CONDA/envs/rona/bin/python"
VLLM_BIN="$CONDA/envs/vllm/bin/vllm"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
SHARDS="${SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}"
PORT=$((20000 + ${SLURM_JOB_ID:-$$} % 20000))
GPUS=$(nvidia-smi -L | wc -l)
MODEL=$("$RONA_PY" -c "from rona_outlets.config import load_settings; print(load_settings('$CONFIG').annotation.model)")

echo "$(date '+%F %T') shard $SHARD/$SHARDS on $(hostname): $GPUS GPU(s), $MODEL, port $PORT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits \
  | awk -F'[^0-9]+' '{for (i = NF; i > 0; i--) if ($i != "") {s += $i; break}} END {print s + 0}')
if [[ "$MODEL" == *31B* ]] && [ "$MEM_MB" -lt 70000 ] && [[ "${VLLM_ARGS:-}" != *quantization* ]]; then
  echo "the GPU(s) have ${MEM_MB} MB in all, too little for $MODEL in bf16: use an 80 GB GPU (the partition"
  echo "of hpc/site.sh), or set"
  echo "VLLM_ARGS=\"--quantization fp8\" (weights in 8 bits; report it with the results)"
  exit 1
fi
export RONA_SERVER="gpus=$GPUS; memory_mb=$MEM_MB; max_model_len=${MAX_MODEL_LEN:-12288}; vllm_args=${VLLM_ARGS:-}"

export PATH="$(dirname "$VLLM_BIN"):$PATH"
"$VLLM_BIN" serve "$MODEL" \
  --host 127.0.0.1 --port "$PORT" \
  --tensor-parallel-size "$GPUS" \
  --max-model-len "${MAX_MODEL_LEN:-12288}" \
  --max-num-seqs "${MAX_NUM_SEQS:-64}" \
  --gpu-memory-utilization "${GPU_MEM:-0.92}" \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 0, "audio": 0}' \
  --seed 13 \
  ${VLLM_ARGS:-} > "logs/vllm-${SLURM_JOB_ID:-local}-$SHARD.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true' EXIT

for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
  if ! kill -0 "$SERVER" 2>/dev/null; then
    echo "vLLM stopped while starting:"; tail -40 "logs/vllm-${SLURM_JOB_ID:-local}-$SHARD.log"; exit 1
  fi
  sleep 15
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "vLLM did not start in 30 minutes"; exit 1; }
echo "$(date '+%F %T') server up"

"$RONA_PY" -m rona_outlets annotate run --shard "$SHARD/$SHARDS" ${LIMIT:+--limit "$LIMIT"} --config "$CONFIG" --base-url "http://127.0.0.1:$PORT/v1" &
CLIENT=$!
trap 'echo "$(date "+%F %T") time limit near: stopping the shard"; kill -TERM $CLIENT 2>/dev/null || true' TERM
set +e
wait $CLIENT
STATUS=$?
if [ "$STATUS" -gt 128 ] && kill -0 "$CLIENT" 2>/dev/null; then
  wait $CLIENT
  STATUS=$?
fi
echo "$(date '+%F %T') shard $SHARD/$SHARDS finished (exit $STATUS); resubmit the same command to continue"
exit $STATUS
