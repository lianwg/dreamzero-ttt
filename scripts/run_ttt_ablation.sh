#!/usr/bin/env bash
# Run DreamZero eval twice: baseline KV cache vs TTT memory.
#
# Usage (from RLinf repo, after setting paths in env):
#   export DREAMZERO_PATH=/path/to/dreamzero-with-ttt
#   export REPO_PATH=/path/to/RLinf
#   bash /path/to/dreamzero/scripts/run_ttt_ablation.sh libero_spatial_eval_dreamzero
#
# Or run each arm manually:
#   unset USE_TTT_MEMORY          # baseline
#   export USE_TTT_MEMORY=1       # TTT

set -euo pipefail

CONFIG_NAME="${1:-libero_spatial_eval_dreamzero}"
ROBOT_PLATFORM="${2:-LIBERO}"

if [[ -z "${REPO_PATH:-}" ]]; then
  echo "ERROR: set REPO_PATH to your RLinf repo root"
  exit 1
fi

if [[ -z "${DREAMZERO_PATH:-}" ]]; then
  echo "ERROR: set DREAMZERO_PATH to your dreamzero repo (with TTT patches)"
  exit 1
fi

EVAL_SCRIPT="${REPO_PATH}/examples/embodiment/eval_embodiment.sh"
if [[ ! -f "${EVAL_SCRIPT}" ]]; then
  echo "ERROR: cannot find ${EVAL_SCRIPT}"
  exit 1
fi

export ENABLE_TENSORRT=0

run_arm () {
  local tag="$1"
  local use_ttt="$2"
  echo "========================================"
  echo "Running arm: ${tag} (USE_TTT_MEMORY=${use_ttt})"
  echo "========================================"
  if [[ "${use_ttt}" == "1" ]]; then
    export USE_TTT_MEMORY=1
  else
    unset USE_TTT_MEMORY
  fi
  bash "${EVAL_SCRIPT}" "${CONFIG_NAME}" "${ROBOT_PLATFORM}"
}

run_arm "baseline_kv" "0"
run_arm "ttt_memory" "1"

echo "Done. Compare success rate in the two log dirs under ${REPO_PATH}/logs/"
