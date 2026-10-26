"""Watch a trained policy live in the interactive MuJoCo viewer window.

python scripts/play.py --run results/raw/push/her_future_k4/seed_0 --model best_model.pt
Close the window or press Ctrl+C to stop.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.agents.ddpg import DDPG  # noqa: E402
from src.envs.factory import make_env  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--model", default="final_model.pt")
p.add_argument("--episodes", type=int, default=20)
p.add_argument("--slowdown", type=float, default=1.0, help=">1 plays slower than real time")
p.add_argument("--seed", type=int, default=12345)
args = p.parse_args()

run = Path(args.run)
cfg = yaml.safe_load((run / "config.yaml").read_text())
env = make_env(cfg, render_mode="human")
agent = DDPG(env.dims, env.max_u, cfg)
agent.load_state_dict(torch.load(run / args.model, weights_only=False))
dt = env.unwrapped.dt * args.slowdown  # 20 substeps x 0.002 s = 0.04 s per action

try:
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        for t in range(env.T):
            start = time.time()
            u = agent.act(obs["observation"][None], obs["desired_goal"][None],
                          use_target=cfg["eval"]["use_target"])[0]
            obs, _, _, _, info = env.step(u)
            time.sleep(max(0.0, dt - (time.time() - start)))
        d = np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]) * 100
        print(f"episode {ep}: success={bool(info['is_success'])} final distance {d:.1f} cm", flush=True)
        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    env.close()
