"""Print sweep progress: latest epoch and test success of every run under results/raw."""
import json
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "results" / "raw"
rows = []
for csv in sorted(RAW.glob("*/*/seed_*/progress.csv")):
    try:
        df = pd.read_csv(csv)
    except Exception:
        continue
    if df.empty:
        continue
    meta = json.loads((csv.parent / "metadata.json").read_text())
    col = "test/success_rate_paper" if "test/success_rate_paper" in df else "test/success_rate"
    last = df.iloc[-1]
    rows.append({"task": csv.parts[-4], "cond": csv.parts[-3], "seed": csv.parts[-2][5:],
                 "epoch": int(last.epoch), "success": round(float(last[col]), 2),
                 "best": round(float(df[col].max()), 2), "done": bool(meta.get("finished"))})
d = pd.DataFrame(rows)
if d.empty:
    raise SystemExit("no runs")
print(d.groupby(["task", "cond"]).agg(seeds=("seed", "count"), done=("done", "sum"),
      min_epoch=("epoch", "min"), max_epoch=("epoch", "max"),
      mean_success=("success", "mean"), mean_best=("best", "mean")).round(2).to_string())
