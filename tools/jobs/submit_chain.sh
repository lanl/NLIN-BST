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
[[ ! -e "$RUN_ROOT/segment_0000" ]] || { echo 'Segment 0 already exists; refusing to overwrite a prior campaign.' >&2; exit 2; }
export CONFIG_FILE SEGMENT=0
sbatch --export=ALL "$SCRIPT_DIR/run_chain.slurm"
