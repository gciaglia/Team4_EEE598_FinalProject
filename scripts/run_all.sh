#!/usr/bin/env bash
# Full reproduction: main Fig.3 sweep (3 tasks x 3 conditions x 5 seeds), then the Push k-ablation (Fig. 6).
# Safe to re-run: finished runs are skipped, interrupted runs resume from their last checkpoint.
set -uo pipefail
cd "$(dirname "$0")/.."
JOBS="${JOBS:-22}"
echo "$(date '+%F %T') main sweep start"
.venv/bin/python scripts/run_sweep.py --tasks push slide pick_place \
  --conditions ddpg her_final her_future_k4 --seeds 0 1 2 3 4 -j "$JOBS"
echo "$(date '+%F %T') main sweep end (rc=$?); ablation start"
.venv/bin/python scripts/run_sweep.py --tasks push \
  --conditions her_final her_future_k1 her_future_k2 her_future_k4 her_future_k8 her_future_k16 \
  --seeds 0 1 2 3 4 -j "$JOBS"
echo "$(date '+%F %T') ablation end (rc=$?)"
echo ALL_DONE
