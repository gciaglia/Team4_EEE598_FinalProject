#!/usr/bin/env bash
# HER goal-strategy ablation (paper Fig. 6): final vs future k in {1,2,4,8,16}.
set -euo pipefail
cd "$(dirname "$0")/.."
TASKS="${TASKS:-push}"
.venv/bin/python scripts/run_sweep.py --tasks $TASKS \
  --conditions her_final her_future_k1 her_future_k2 her_future_k4 her_future_k8 her_future_k16 \
  --seeds ${SEEDS:-0 1 2 3 4} -j "${JOBS:-20}"
