#!/usr/bin/env bash
set -Eeuo pipefail
# Submit once: bash scripts/submit_chain.sh [path/to/production.conf]
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
CONFIG_FILE="${1:-${SCRIPT_DIR}/production.conf}"
CONFIG_FILE="$(cd "$(dirname "$CONFIG_FILE")" && pwd -P)/$(basename "$CONFIG_FILE")"
[[ -r "$CONFIG_FILE" ]] || { echo "Missing configuration: $CONFIG_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$CONFIG_FILE"
: "${PROJECT_DIR:?Set PROJECT_DIR in configuration}"
: "${RUN_ROOT:?Set RUN_ROOT in configuration}"
: "${FINAL_TIME:?Set FINAL_TIME in configuration}"
[[ "$PROJECT_DIR" = /* && "$RUN_ROOT" = /* ]] || { echo 'PROJECT_DIR and RUN_ROOT must be absolute paths' >&2; exit 2; }
mkdir -p "$RUN_ROOT"

[[ ! -e "$RUN_ROOT/segment_0000" ]] || {
  echo 'Segment 0 already exists; refusing to overwrite a prior campaign.' >&2
  exit 2
}

# Reserve a metadata directory for this chain.
metadata_dir="$RUN_ROOT/chain_metadata"

if ! mkdir "$metadata_dir"; then
  echo "Cannot create $metadata_dir; it may already exist." >&2
  echo "Choose a new RUN_ROOT or inspect the existing campaign." >&2
  exit 2
fi

# Save the configuration and batch script for this particular run.
cp "$CONFIG_FILE" "$metadata_dir/production.conf"
cp "$SCRIPT_DIR/run_chain.slurm" "$metadata_dir/run_chain.slurm"

# Reduce the chance of accidentally editing the saved copies.
chmod 444 "$metadata_dir/production.conf"
chmod 444 "$metadata_dir/run_chain.slurm"

# Tell this chain to use its own saved files.
export CONFIG_FILE="$metadata_dir/production.conf"
export CHAIN_SCRIPT="$metadata_dir/run_chain.slurm"
export SEGMENT=0

echo "Saved run configuration: $CONFIG_FILE"
echo "Saved batch script:      $CHAIN_SCRIPT"

# Submit segment 0 using the saved batch script.
sbatch --export=ALL \
  --output="$RUN_ROOT/slurm-%j.out" \
  --error="$RUN_ROOT/slurm-%j.err" \
  "$CHAIN_SCRIPT"
