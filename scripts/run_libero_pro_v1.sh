#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -f .env.local ]]; then
  set -a
  source .env.local
  set +a
fi

export LIBERO_TYPE=pro
export CODEX_MODEL=gpt-6-astra
export CODEX_REASONING_EFFORT=low
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset CUDA_VISIBLE_DEVICES MUJOCO_EGL_DEVICE_ID

exec .venv/bin/python -B -m scripts.run_libero_pro_v1 "$@"
