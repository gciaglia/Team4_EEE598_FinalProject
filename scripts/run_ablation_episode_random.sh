#!/usr/bin/env bash
# HER goal-strategy ablation, part 2 (paper Fig. 6): `episode` and `random` strategies, k in {1,2,4,8,16}.
# Complements scripts/run_ablation.sh (final + future). 50 runs on Push; about 9-10 h with 25 in parallel.
set -euo pipefail
cd "$(dirname "$0")/.."
TASKS="${TASKS:-push}"
.venv/bin/python scripts/run_sweep.py --tasks $TASKS \
  --conditions her_episode_k4 her_random_k4 her_episode_k1 her_random_k1 her_episode_k16 her_random_k16 \
               her_episode_k2 her_random_k2 her_episode_k8 her_random_k8 \
  --seeds ${SEEDS:-0 1 2 3 4} -j "${JOBS:-25}"
