"""Deterministic evaluation (exploration disabled) on a fixed, method-independent goal set."""
import argparse

import numpy as np
import torch

from src.training.rollout import rollout

EVAL_SEED_BASE = 10_000_000


def eval_seeds(epoch, n):
    """Reset seeds depend only on (epoch, episode index): identical across methods and run seeds."""
    return EVAL_SEED_BASE + epoch * 1000 + np.arange(n)


def evaluate(envs, agent, n_episodes, epoch, use_target=True):
    seeds = eval_seeds(epoch, n_episodes)
    stats = []
    for start in range(0, n_episodes, len(envs)):
        chunk = seeds[start:start + len(envs)]
        _, s = rollout(envs[:len(chunk)], agent, explore=None, use_target=use_target, seeds=chunk)
        stats.append(s)
    out = {
        "test/success_rate": float(np.concatenate([s["success"] for s in stats]).mean()),
        "test/return": float(np.concatenate([s["return"] for s in stats]).mean()),
        "test/final_dist": float(np.concatenate([s["final_dist"] for s in stats]).mean()),
        "test/n_episodes": n_episodes,
    }
    if "paper_success" in stats[0]:
        out["test/success_rate_paper"] = float(np.concatenate([s["paper_success"] for s in stats]).mean())
    return out


def main():
    """Evaluate a saved model: python -m src.evaluation.evaluate --run results/raw/push/her_future_k4/seed_0"""
    from pathlib import Path

    import yaml

    from src.agents.ddpg import DDPG
    from src.envs.factory import make_env

    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="final_model.pt")
    p.add_argument("--episodes", type=int, default=100)
    args = p.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    torch.set_num_threads(1)
    envs = [make_env(cfg) for _ in range(min(16, args.episodes))]
    agent = DDPG(envs[0].dims, envs[0].max_u, cfg)
    agent.load_state_dict(torch.load(run / args.model, weights_only=False))
    print(evaluate(envs, agent, args.episodes, epoch=999, use_target=cfg["eval"]["use_target"]))


if __name__ == "__main__":
    main()
