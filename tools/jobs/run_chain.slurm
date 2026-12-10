#!/usr/bin/env bash
#SBATCH --job-name=nlin-bst
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --time=04:00:00
#SBATCH --qos=long
#SBATCH --signal=B:USR1@900
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
# Add site-specific --account, --partition, --qos, etc.
module load gcc/13.2.0
module load openmpi/4.1.6-gcc_13.2.0
set -Eeuo pipefail
: "${CONFIG_FILE:?Submit with scripts/submit_chain.sh}"
: "${CHAIN_SCRIPT:?CHAIN_SCRIPT must point to the saved run_chain.slurm}"
# shellcheck disable=SC1090
source "$CONFIG_FILE"
: "${SEGMENT:=0}"
: "${MAX_SEGMENTS:=100}"
: "${EXE:=${PROJECT_DIR}/build/nlin_wave_bs}"
: "${CHECKPOINT_EVERY:=1000}"
: "${OUTPUT_EVERY:=200}"
[[ ${#PHYSICS_ARGS[@]} -gt 0 ]] || { echo 'PHYSICS_ARGS must be populated' >&2; exit 2; }
cd "$PROJECT_DIR"
seg_name=$(printf 'segment_%04d' "$SEGMENT")
seg_dir="$RUN_ROOT/$seg_name"
mkdir -p "$seg_dir"
stop_file="$seg_dir/stop.request"
stop_completed="$seg_dir/walltime_stop.completed"
checkpoint="$seg_dir/checkpoint_latest.bin"
rm -f "$stop_file" "$stop_completed"
restart=()
if (( SEGMENT > 0 )); then
  prev=$(printf 'segment_%04d' "$((SEGMENT - 1))")
  prev_checkpoint="$RUN_ROOT/$prev/checkpoint_latest.bin"
  [[ -s "$prev_checkpoint" ]] || { echo "Missing previous checkpoint: $prev_checkpoint" >&2; exit 2; }
  restart=(--restart-from "$prev_checkpoint")
fi
on_warning() { echo 'Slurm walltime warning: requesting checkpoint/stop' >&2; : > "$stop_file"; }
trap on_warning USR1
srun "$EXE" "${PHYSICS_ARGS[@]}" "${restart[@]}" \
  --outdir "$seg_dir" --t-final "$FINAL_TIME" \
  --checkpoint-file "$checkpoint" --checkpoint-every "$CHECKPOINT_EVERY" \
  --checkpoint-at-end --output-every "$OUTPUT_EVERY" &
mpi_pid=$!
set +e
while true; do
  wait "$mpi_pid"
  rc=$?
  if (( rc > 128 )) && kill -0 "$mpi_pid" 2>/dev/null; then continue; fi
  break
done
set -e
if (( rc != 0 )); then echo "MPI failed ($rc); no automatic resubmission" >&2; exit "$rc"; fi
[[ -s "$checkpoint" ]] || { echo 'No committed checkpoint: refusing resubmission' >&2; exit 3; }
# Rebuild combined output through the segment that just finished.
if ! python3 "$PROJECT_DIR/tools/jobs/combine_segments.py" "$RUN_ROOT" --through "$SEGMENT"; then
  echo "WARNING: Could not update combined output; see the error above." >&2
fi
if [[ -f "$stop_completed" ]]; then
  next=$((SEGMENT + 1))
  echo "Checkpoint safely committed; queueing continuation segment $next"

  export SEGMENT="$next"

  sbatch --dependency="afterok:${SLURM_JOB_ID}" \
    --export=ALL \
    --output="$RUN_ROOT/slurm-%j.out" \
    --error="$RUN_ROOT/slurm-%j.err" \
    "$CHAIN_SCRIPT"
else
  echo 'Target time reached; no successor submitted.'
fi
