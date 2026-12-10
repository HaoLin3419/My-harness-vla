#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_libero_pro_v1.sh \
  --baseline-case-file scripts/libero_pro_matched_cases.json \
  "$@"
