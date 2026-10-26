#!/usr/bin/env bash
# DDPG+HER: final (paper Fig. 3 blue) and future k=4 (paper Fig. 3 red), 5 seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
TASKS="${TASKS:-push slide pick_place}"
.venv/bin/python scripts/run_sweep.py --tasks $TASKS --conditions her_final her_future_k4 --seeds ${SEEDS:-0 1 2 3 4} -j "${JOBS:-20}"
