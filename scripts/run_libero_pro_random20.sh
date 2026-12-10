#!/usr/bin/env bash
# Run the fixed LIBERO-PRO evaluation cases listed below, in order.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Load local model, LIBERO assets, and checkpoint paths without storing API keys.
if [[ -f .env.local ]]; then
  set -a
  source .env.local
  set +a
fi

export CODEX_MODEL="gpt-6-astra"
export CODEX_REASONING_EFFORT="low"
export LIBERO_TYPE="pro"

# These are the RPent defaults from the fixed submission. They are explicit so
# a later shell change cannot silently alter this batch.
MAX_TURNS="${MAX_TURNS:-100}"
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-10000}"
PLANNER_TIMEOUT_S="${PLANNER_TIMEOUT_S:-1200}"
readonly CUDA_DEVICE=7

# Fixed suite, task ID, and evaluation seed in execution order.
CASES=(
  "libero_goal_swap|0|1"
  "libero_goal_swap|0|5"
  "libero_goal_swap|1|1"
  "libero_goal_task|0|1"
  "libero_goal_task|0|5"
  "libero_goal_task|1|1"
  "libero_object_swap|0|1"
  "libero_object_swap|0|5"
  "libero_object_swap|1|1"
  "libero_object_task|0|1"
  "libero_object_task|0|5"
  "libero_object_task|1|1"
  "libero_spatial_swap|0|1"
  "libero_spatial_swap|0|5"
  "libero_spatial_swap|1|1"
  "libero_spatial_task|0|1"
  "libero_spatial_task|0|5"
  "libero_spatial_task|1|1"
  "libero_10_task|0|2"
  "libero_10_task|0|9"
  "libero_10_task|1|1"
)

printf 'Running %d LIBERO-PRO cases with model=%s reasoning=%s gpu=%s\n' \
  "${#CASES[@]}" "${CODEX_MODEL}" "${CODEX_REASONING_EFFORT}" "$CUDA_DEVICE"
printf '%s\n' "${CASES[@]}"

if [[ "${1:-}" != "--run" ]]; then
  printf '\nPlan only. Re-run with --run to start the %d episodes.\n' "${#CASES[@]}"
  exit 0
fi

# Resolve the relay exactly as the Codex Planner will, before starting any case.
.venv/bin/python -B - <<'PY'
import os

from rpent.planner.codex import CodexPlanner

base_url = os.environ.get("CODEX_BASE_URL")
api_key = os.environ.get("CODEX_API_KEY")
if bool(base_url) != bool(api_key):
    raise SystemExit("Set both CODEX_BASE_URL and CODEX_API_KEY when overriding the Codex relay.")

planner = CodexPlanner(output_dir=".", dashboard_events=None)
if not planner._base_url or not planner._api_key:
    raise SystemExit("Configure a relay in your Codex home or set both CODEX_BASE_URL and CODEX_API_KEY.")
PY

# Wait for an idle GPU before launching the first case.
wait_for_gpu() {
  local snapshot processes memory_used utilization
  local usage_pattern='^[[:space:]]*([0-9]+)[[:space:]]*,[[:space:]]*([0-9]+)[[:space:]]*$'

  if ! command -v nvidia-smi >/dev/null; then
    printf 'nvidia-smi is required to check GPU %s.\n' "$CUDA_DEVICE" >&2
    return 1
  fi

  while true; do
    if snapshot="$(nvidia-smi --id="$CUDA_DEVICE" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)" &&
       processes="$(nvidia-smi --id="$CUDA_DEVICE" --query-compute-apps=pid --format=csv,noheader,nounits)" &&
       [[ "$snapshot" =~ $usage_pattern ]]; then
      memory_used="${BASH_REMATCH[1]}"
      utilization="${BASH_REMATCH[2]}"
      if [[ -z "${processes//[[:space:]]/}" ]] && (( 10#$memory_used <= 512 && 10#$utilization == 0 )); then
        printf 'GPU %s is idle; starting the batch.\n' "$CUDA_DEVICE"
        return 0
      fi
      printf 'Waiting for GPU %s (%s MiB used, %s%% utilization). Checking again in 30 seconds.\n' \
        "$CUDA_DEVICE" "$memory_used" "$utilization"
    else
      printf 'Could not read GPU %s status. Checking again in 30 seconds.\n' "$CUDA_DEVICE" >&2
    fi
    sleep 30
  done
}

wait_for_gpu

for case_line in "${CASES[@]}"; do
  IFS='|' read -r suite task seed <<< "${case_line}"
  args=(
    --env libero
    --libero-type pro
    --planner codex
    --model "${CODEX_MODEL}"
    --suite "${suite}"
    --task "${task}"
    --seed "${seed}"
    --max-turns "${MAX_TURNS}"
    --max-episode-steps "${MAX_EPISODE_STEPS}"
    --planner-timeout-s "${PLANNER_TIMEOUT_S}"
    --cuda-device "$CUDA_DEVICE"
  )
  printf '\n=== %s task %s seed %s ===\n' "${suite}" "${task}" "${seed}"
  .venv/bin/rpent "${args[@]}"
done
