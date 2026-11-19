#!/usr/bin/env bash
# Count-based exploration baseline (paper Fig. 3, footnote 6): DDPG + alpha/sqrt(N) bonus over 1 cm
# cells of (object - goal), alpha = 1, beta = 1 cm. Results go to results/raw/<task>/ddpg_count/.
# 15 runs; about 6-7 h with 15 in parallel on the 24-thread machine used for this report.
set -euo pipefail
cd "$(dirname "$0")/.."
TASKS="${TASKS:-push slide pick_place}"
.venv/bin/python scripts/run_sweep.py --tasks $TASKS --conditions ddpg_count --seeds ${SEEDS:-0 1 2 3 4} -j "${JOBS:-15}"
