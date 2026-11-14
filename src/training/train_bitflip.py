"""DQN / DQN+HER on bit-flipping (paper Fig. 1).

python -m src.training.train_bitflip --n-bits 30 --seed 0 [--set her.strategy=none]
Results: results/raw/bitflip/n<NN>/<dqn|dqn_her_final>/seed_<s>/
"""
import argparse
import fcntl
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.agents.dqn import DQN
from src.envs.bitflip import BitFlipEnv
from src.replay.her_buffer import HERReplayBuffer, sample_transitions
from src.utils.config import config_hash, load_config
from src.utils.logger import CSVLogger, run_metadata, write_json
from src.utils.seeding import set_global_seeds

REPO = Path(__file__).resolve().parents[2]
EVAL_SEED_BASE = 10_000_000


def bitflip_condition(cfg):
    her = cfg["her"]
    if her["strategy"] == "none":
        return "dqn"
    return "dqn_her_final" if her["strategy"] == "final" else f"dqn_her_{her['strategy']}_k{her['k']}"


def rollout(env, agent, rng=None, eps=None, use_target=False):
    """One episode of T = n moves in every parallel env. Success = goal reached at any step."""
    B, T, n = env.B, env.T, env.n
    o = np.zeros((B, T + 1, n), np.uint8)
    g = np.zeros((B, T, n), np.uint8)
    u = np.zeros((B, T, 1), np.float32)
    obs = env.reset()
    o[:, 0], g[:] = obs["observation"], obs["desired_goal"][:, None]
    reached = np.zeros(B, bool)
    n_random = 0
    for t in range(T):
        a = agent.act(o[:, t], g[:, t], use_target=use_target)
        if eps is not None:
            a, is_random = agent.explore(a, rng, eps)
            n_random += int(is_random.sum())
        obs, r, succ = env.step(a)
        o[:, t + 1] = obs["observation"]
        u[:, t, 0] = a
        reached |= succ
    return {"o": o, "ag": o, "g": g, "u": u}, {"success": reached.astype(np.float32),
                                              "random_frac": n_random / (B * T)}


def evaluate(n_bits, agent, n_episodes, epoch, use_target):
    env = BitFlipEnv(n_bits, n_episodes, seed=EVAL_SEED_BASE + epoch)  # same goals for every method/seed
    _, st = rollout(env, agent, use_target=use_target)
    return float(st["success"].mean())


def train(cfg, run_dir):
    seed, n = cfg["seed"], cfg["n_bits"]
    set_global_seeds(seed, cfg.get("torch_threads", 1))
    explore_rng, buffer_rng, norm_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    env = BitFlipEnv(n, cfg["episodes_per_cycle"], seed=seed * 1000)
    agent = DQN(n, cfg)
    her = cfg["her"]
    buf = HERReplayBuffer(env.dims, env.T, cfg["buffer_size"], env.compute_reward, her["strategy"], her["k"],
                          rng=buffer_rng, dtype=np.uint8)
    batch_size = cfg["batch_size"] * cfg.get("emulated_workers", 1)
    logger = CSVLogger(run_dir / "progress.csv")
    t0, env_steps, best = time.time(), 0, -1.0
    for epoch in range(cfg["epochs"]):
        acc = {k: [] for k in ("q_loss", "q", "target_q", "her_frac", "batch_r")}
        tr_succ, tr_rand = [], []
        for _ in range(cfg["cycles_per_epoch"]):
            ep, st = rollout(env, agent, explore_rng, eps=cfg["random_eps"])
            buf.store_episodes(ep)
            agent.o_norm.update(ep["o"])
            tr = sample_transitions(ep, env.B * env.T, buf.strategy, buf.relabel_p, env.compute_reward, norm_rng)
            agent.g_norm.update(tr["g"])
            env_steps += env.B * env.T
            tr_succ.append(st["success"].mean())
            tr_rand.append(st["random_frac"])
            for _ in range(cfg["updates_per_cycle"]):
                b = buf.sample(batch_size)
                m = agent.update(b)
                for k, v in m.items():
                    acc[k].append(v)
                acc["her_frac"].append(b["her"].mean())
                acc["batch_r"].append(b["r"].mean())
            agent.update_targets()
        if not np.isfinite(np.mean(acc["q_loss"])):
            raise FloatingPointError(f"non-finite loss at epoch {epoch}")
        test = evaluate(n, agent, cfg["eval"]["n_episodes"], epoch, cfg["eval"]["use_target"])
        logger.log({"epoch": epoch, "env_steps": env_steps, "wall_time_s": round(time.time() - t0, 1),
                    "test/success_rate": test, "train/success_rate": float(np.mean(tr_succ)),
                    "train/random_action_frac": float(np.mean(tr_rand)),
                    **{f"train/{k}": float(np.mean(v)) for k, v in acc.items()},
                    "replay/transitions": buf.n_transitions})
        print(f"[n={n} {run_dir.parent.name}/{run_dir.name}] epoch {epoch:3d} test_success {test:.3f} "
              f"q {np.mean(acc['q']):.2f} t={time.time() - t0:.0f}s", flush=True)
        if test > best:
            best = test
            torch.save(agent.state_dict(), run_dir / "best_model.pt")
    torch.save(agent.state_dict(), run_dir / "final_model.pt")
    return time.time() - t0, env_steps, best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(REPO / "configs" / "bitflip.yaml"))
    p.add_argument("--n-bits", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--out-root", default=str(REPO / "results" / "raw"))
    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    cfg["n_bits"], cfg["seed"] = args.n_bits, args.seed
    run_dir = Path(args.out_root) / "bitflip" / f"n{args.n_bits:02d}" / bitflip_condition(cfg) / f"seed_{args.seed}"
    meta_path = run_dir / "metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()).get("finished"):
        print(f"{run_dir} already finished; skipping")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = open(run_dir / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"{run_dir} is being trained by another process; skipping")
        return
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    meta = run_metadata(cfg, config_hash(cfg))
    write_json(meta_path, meta)
    wall, steps, best = train(cfg, run_dir)
    meta.update({"finished": True, "total_wall_time_s": round(wall, 1), "env_steps": steps, "best_test_success": best})
    write_json(meta_path, meta)


if __name__ == "__main__":
    main()
