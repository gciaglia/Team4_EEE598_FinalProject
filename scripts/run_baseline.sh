#!/usr/bin/env bash
# Vanilla DDPG (sparse reward, no HER) on the paper tasks, 5 seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
TASKS="${TASKS:-push slide pick_place}"
.venv/bin/python scripts/run_sweep.py --tasks $TASKS --conditions ddpg --seeds ${SEEDS:-0 1 2 3 4} -j "${JOBS:-20}"
