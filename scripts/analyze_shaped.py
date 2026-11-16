"""Fig. 5 diagnostics: what do policies trained on the shaped reward actually do with the object?

For every final model of the sparse and shaped runs, run held-out episodes and record success, the
final object-goal distance relative to the initial one, and how often the object is moved at all
(the paper notes shaped rewards can teach the agent "not to touch the box at all").

python scripts/analyze_shaped.py [--episodes 160]
Writes results/summary/shaped_reward_behaviour.csv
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
MOVED = 0.02  # object counts as touched if it ends more than 2 cm from where it started

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=160)
args = p.parse_args()
torch.set_num_threads(1)

rows = []
for task in ("push", "slide", "pick_place"):
    for reward, folder in (("sparse", task), ("shaped", f"{task}_shaped")):
        for cond in ("ddpg", "her_final"):
            for run in sorted((REPO / "results" / "raw" / folder / cond).glob("seed_*")):
                if not (run / "final_model.pt").exists():
                    continue
                cfg = yaml.safe_load((run / "config.yaml").read_text())
                envs = [make_env(cfg) for _ in range(16)]
                agent = DDPG(envs[0].dims, envs[0].max_u, cfg)
                agent.load_state_dict(torch.load(run / "final_model.pt", weights_only=False))
                seeds = EVAL_SEED_BASE + 999_000 + np.arange(args.episodes)
                d0, d1, moved, sp = [], [], [], []
                for s in range(0, args.episodes, 16):
                    ep, st = rollout(envs, agent, use_target=cfg["eval"]["use_target"], seeds=seeds[s:s + 16])
                    d0.append(np.linalg.norm(ep["ag"][:, 0] - ep["g"][:, 0], axis=-1))
                    d1.append(np.linalg.norm(ep["ag"][:, -1] - ep["g"][:, -1], axis=-1))
                    moved.append(np.linalg.norm(ep["ag"][:, -1] - ep["ag"][:, 0], axis=-1) > MOVED)
                    sp.append(st["paper_success"])
                d0, d1, moved, sp = map(np.concatenate, (d0, d1, moved, sp))
                rows.append({"task": task, "reward": reward, "condition": cond, "seed": int(run.name[5:]),
                             "success_paper": sp.mean(), "object_moved_frac": moved.mean(),
                             "init_dist_cm": 100 * d0.mean(), "final_dist_cm": 100 * d1.mean(),
                             "closer_than_start_frac": (d1 < d0).mean()})
                print(rows[-1], flush=True)

df = pd.DataFrame(rows)
out = REPO / "results" / "summary" / "shaped_reward_behaviour.csv"
df.to_csv(out, index=False)
print(df.groupby(["task", "reward", "condition"])[
    ["success_paper", "object_moved_frac", "init_dist_cm", "final_dist_cm", "closer_than_start_frac"]
].mean().round(3).to_string())
