"""Record GIF/MP4 rollouts of a trained policy (deterministic, exploration off).

MUJOCO_GL=egl python scripts/record_video.py --run results/raw/push/her_future_k4/seed_0 --episodes 5
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.agents.ddpg import DDPG  # noqa: E402
from src.envs.factory import make_env  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--model", default="final_model.pt")
p.add_argument("--episodes", type=int, default=5)
p.add_argument("--out", default=None)
p.add_argument("--seed", type=int, default=12345)
args = p.parse_args()

run = Path(args.run)
cfg = yaml.safe_load((run / "config.yaml").read_text())
env = make_env(cfg, render_mode="rgb_array")
agent = DDPG(env.dims, env.max_u, cfg)
agent.load_state_dict(torch.load(run / args.model, weights_only=False))
use_target = cfg["eval"]["use_target"]

frames, results = [], []
for ep in range(args.episodes):
    obs, _ = env.reset(seed=args.seed + ep)
    frames.append(env.render())
    for t in range(env.T):
        u = agent.act(obs["observation"][None], obs["desired_goal"][None], use_target=use_target)[0]
        obs, r, _, _, info = env.step(u)
        frames.append(env.render())
    d = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
    results.append((bool(info["is_success"]), d))
    frames += [frames[-1]] * 10  # pause between episodes
    print(f"episode {ep}: success={bool(info['is_success'])} final_dist={d * 100:.1f} cm")

out = Path(args.out) if args.out else Path("figures") / "videos" / f"{run.parts[-3]}_{run.parts[-2]}_{run.parts[-1]}.gif"
out.parent.mkdir(parents=True, exist_ok=True)
imageio.mimsave(out, [f[::2, ::2] for f in frames], duration=1 / 25, loop=0)
print(f"saved {out} ({sum(s for s, _ in results)}/{len(results)} successful)")
