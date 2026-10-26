#!/usr/bin/env bash
# Start the Push k-ablation as soon as the main sweep is down to its tail (< 6 training processes),
# instead of waiting for its very last run. Per-run locks make overlap with run_all.sh safe.
cd "$(dirname "$0")/.."
sleep 1800
while [ "$(pgrep -fc 'src.training.train --config configs/(push|slide|pick_place)')" -ge 6 ]; do sleep 120; done
echo "$(date '+%F %T') early ablation start"
JOBS=22 scripts/run_ablation.sh
echo "$(date '+%F %T') early ablation end"
