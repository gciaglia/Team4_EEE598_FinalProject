"""Pick-and-place: split test success by goal location (on the table vs in the air).

The modern env places the goal on the table in ~50% of episodes (paper: always in the air,
10-45 cm). A policy that can only push is capped near 50% overall; this script checks that.

python scripts/analyze_goal_height.py [--task pick_place] [--episodes 400]
Writes results/summary/<task>_goal_height.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.agents.ddpg import DDPG  # noqa: E402
from src.envs.factory import make_env  # noqa: E402
from src.evaluation.evaluate import EVAL_SEED_BASE  # noqa: E402
from src.training.rollout import rollout  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ON_TABLE_MARGIN = 0.01  # goal z within 1 cm of the object's resting height counts as "on the table"

p = argparse.ArgumentParser()
p.add_argument("--task", default="pick_place")
p.add_argument("--episodes", type=int, default=400)
p.add_argument("--model", default="final_model.pt")
args = p.parse_args()
torch.set_num_threads(1)

rows = []
for run in sorted((REPO / "results" / "raw" / args.task).glob("*/seed_*")):
    if not (run / args.model).exists():
        continue
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    envs = [make_env(cfg) for _ in range(16)]
    agent = DDPG(envs[0].dims, envs[0].max_u, cfg)
    agent.load_state_dict(torch.load(run / args.model, weights_only=False))
    seeds = EVAL_SEED_BASE + 999_000 + np.arange(args.episodes)  # same held-out goals for every run
    goal_z, succ_paper, succ_env = [], [], []
    for s in range(0, args.episodes, 16):
        ep, st = rollout(envs, agent, use_target=cfg["eval"]["use_target"], seeds=seeds[s:s + 16])
        rest_z = ep["ag"][:, 0, 2]  # object starts resting on the table
        goal_z.append(ep["g"][:, 0, 2] - rest_z)
        succ_paper.append(st["paper_success"])
        succ_env.append(st["success"])
    dz, sp, se = (np.concatenate(x) for x in (goal_z, succ_paper, succ_env))
    table = dz < ON_TABLE_MARGIN
    rows.append({"condition": run.parent.name, "seed": int(run.name[5:]),
                 "frac_goals_on_table": table.mean(),
                 "success_paper_all": sp.mean(), "success_paper_table": sp[table].mean(),
                 "success_paper_air": sp[~table].mean(), "success_env_all": se.mean(),
                 "success_env_table": se[table].mean(), "success_env_air": se[~table].mean()})
    print(rows[-1], flush=True)

df = pd.DataFrame(rows)
out = REPO / "results" / "summary" / f"{args.task}_goal_height.csv"
df.to_csv(out, index=False)
print(df.groupby("condition").agg(["mean", "std"]).round(3).T.to_string())
print(f"wrote {out}")
