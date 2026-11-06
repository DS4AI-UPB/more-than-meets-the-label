#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA="${CONDA:-$HOME/miniconda3}"
VLLM_VERSION="${VLLM_VERSION:-}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

if [ ! -x "$CONDA/bin/conda" ]; then
  echo ">> installing Miniconda in $CONDA"
  curl -fsSL -o /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash /tmp/miniconda.sh -b -p "$CONDA"
fi
source "$CONDA/etc/profile.d/conda.sh"

if [ "${FRESH_VLLM:-0}" = "1" ] && [ -d "$CONDA/envs/vllm" ]; then
  echo ">> FRESH_VLLM=1: deleting the vllm environment"
  conda env remove -y -n vllm
fi
if [ ! -d "$CONDA/envs/vllm" ]; then
  echo ">> environment vllm (requirements-vllm.txt)"
  conda create -y -n vllm python=3.12
fi
if [ -n "$VLLM_VERSION" ]; then
  conda run -n vllm pip install "vllm==$VLLM_VERSION" "huggingface_hub[cli]"
else
  conda run -n vllm pip install -r "$REPO/requirements-vllm.txt"
fi
FI=$(conda run -n vllm python -c 'import importlib.metadata as m
def v(p):
    try: return m.version(p)
    except m.PackageNotFoundError: return ""
print(v("flashinfer-python"), v("flashinfer-cubin"))')
read -r FI_PY FI_CUBIN <<< "$FI"
if [ -n "$FI_PY" ] && [ -n "${FI_CUBIN:-}" ] && [ "$FI_PY" != "$FI_CUBIN" ]; then
  echo ">> flashinfer-cubin $FI_CUBIN -> $FI_PY (to match flashinfer-python)"
  conda run -n vllm pip install "flashinfer-cubin==$FI_PY"
fi
conda run -n vllm pip freeze > "$REPO/requirements-vllm-lock.txt"
echo ">> the exact vllm environment: requirements-vllm-lock.txt"
if [ ! -d "$CONDA/envs/rona" ]; then
  echo ">> environment rona (this repository)"
  conda create -y -n rona python=3.12
fi
echo ">> environment rona (requirements-gpu.txt and requirements-dev.txt: the analyses, the annotation client, torch,"
echo "   transformers, pytest and ruff)"
conda run -n rona pip install -r "$REPO/requirements-gpu.txt" -r "$REPO/requirements-dev.txt"
conda run -n rona pip install -e "$REPO" --no-deps

MODEL="${MODEL:-$(conda run -n rona python -c 'from rona_outlets.config import load_settings; print(load_settings().annotation.model)')}"
echo ">> model $MODEL -> $HF_HOME"
echo "   Gemma is gated: accept the licence on https://huggingface.co/$MODEL first, then log in once."
conda run -n vllm hf auth whoami >/dev/null 2>&1 || conda run --no-capture-output -n vllm hf auth login
conda run --no-capture-output -n vllm hf download "$MODEL"

for M in $(conda run -n rona python -c 'from rona_outlets.config import load_settings as l; s=l(); print(" ".join([s.embeddings.model, *s.transformer.models]))'); do
  [ "$M" = "lsa" ] || conda run --no-capture-output -n vllm hf download "$M"
done

cat <<MSG

Done. Remember for the jobs (or put it in ~/.bashrc):
  export HF_HOME=$HF_HOME
Next: copy data/articles.csv here from your computer, check the account and partition in
hpc/site.sh, make the plan here (python -m rona_outlets annotate plan), then:
  bash hpc/submit.sh --pilot
  bash hpc/submit.sh 4
MSG
