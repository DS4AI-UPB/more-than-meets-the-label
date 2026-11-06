: "${ACCOUNT=phd}"
: "${PARTITION:=dgxh100}"
: "${MAX_PARALLEL:=2}"
export ACCOUNT PARTITION MAX_PARALLEL
if [ -n "$ACCOUNT" ]; then export SBATCH_ACCOUNT="$ACCOUNT"; fi
SBATCH_SITE=(--partition="$PARTITION")
if [ -n "$ACCOUNT" ]; then SBATCH_SITE+=(--account="$ACCOUNT"); fi
