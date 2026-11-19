"""DDPG / DDPG+HER training (paper Algorithm 1 + Appendix A schedule).

Usage:
  python -m src.training.train --config configs/push.yaml --seed 0 [--set her.strategy=none] [--resume]
"""
import argparse
import fcntl
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.agents.ddpg import DDPG
from src.envs.factory import make_env
from src.exploration.count_based import CountBonus
from src.evaluation.evaluate import evaluate
from src.replay.her_buffer import HERReplayBuffer, sample_transitions
from src.training.rollout import rollout
from src.utils.config import condition_name, config_hash, load_config
from src.utils.logger import CSVLogger, run_metadata, write_json
from src.utils.seeding import set_global_seeds

REPO = Path(__file__).resolve().parents[2]


def _rng_state(rng):
    return rng.bit_generator.state


def _set_rng_state(rng, state):
    rng.bit_generator.state = state


class Trainer:
    def __init__(self, cfg, run_dir, resume=False):
        self.cfg, self.run_dir = cfg, Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        seed = cfg["seed"]
        set_global_seeds(seed, cfg.get("torch_threads", 1))
        ss = np.random.SeedSequence(seed)
        self.explore_rng, self.buffer_rng, self.norm_rng = (np.random.default_rng(s) for s in ss.spawn(3))

        n_par = cfg["episodes_per_cycle"]
        self.envs = [make_env(cfg, training=True) for _ in range(n_par)]
        for i, env in enumerate(self.envs):  # seed each env's RNG stream once; later resets continue it
            env.reset(seed=seed * 1000 + i)
        self.eval_envs = [make_env(cfg) for _ in range(min(16, cfg["eval"]["n_episodes"]))]
        env0 = self.envs[0]
        self.T, self.dims = env0.T, env0.dims

        self.agent = DDPG(self.dims, env0.max_u, cfg)
        her = cfg["her"]
        # Count-based exploration baseline (paper footnote 6): env reward + alpha / sqrt(N(cell)).
        cb = cfg.get("count_based") or {}
        self.count = CountBonus(cb.get("alpha", 1.0), cb.get("beta", 0.01)) if cb.get("enabled") else None
        reward_fn = env0.compute_reward
        if self.count is not None:
            reward_fn = lambda ag2, g: env0.compute_reward(ag2, g) + self.count.bonus(ag2, g)  # noqa: E731
        self.buffer = HERReplayBuffer(self.dims, self.T, cfg["buffer_size"], reward_fn,
                                      her["strategy"], her["k"], rng=self.buffer_rng)
        self.batch_size = cfg["batch_size"] * cfg.get("emulated_workers", 1)
        self.explore = {"random_eps": cfg["random_eps"], "noise_frac": cfg["noise_frac"]}

        self.start_epoch, self.env_steps, self.episodes, self.wall_offset = 0, 0, 0, 0.0
        self.best_success = -1.0
        self.ckpt_path = self.run_dir / "checkpoint.pt"
        if resume and self.ckpt_path.exists():
            self._load_checkpoint()
        self.logger = CSVLogger(self.run_dir / "progress.csv", resume=resume and self.start_epoch > 0)
        if self.start_epoch > 0:
            self.logger.truncate_to_epoch(self.start_epoch - 1)

    # ------------------------------------------------------------------ data
    def _update_normalizers(self, episodes):
        # Observations: every observation encountered. Goals: the goal distribution the
        # networks are trained on (original goals, plus hindsight goals when HER is on).
        self.agent.o_norm.update(episodes["o"])
        tr = sample_transitions(episodes, episodes["u"].shape[0] * self.T, self.buffer.strategy,
                                self.buffer.relabel_p, self.envs[0].compute_reward, self.norm_rng)
        self.agent.g_norm.update(tr["g"])

    # ------------------------------------------------------------------ main loop
    def train(self):
        cfg = self.cfg
        t_start = time.time() - self.wall_offset
        for epoch in range(self.start_epoch, cfg["epochs"]):
            acc = {k: [] for k in ("critic_loss", "actor_loss", "q", "q_pi", "target_q",
                                   "target_q_unclipped_max", "action_reg", "her_frac", "batch_r")}
            tr_succ, tr_paper, tr_rand, tr_act_abs, tr_act_std = [], [], [], [], []
            for _ in range(cfg["cycles_per_epoch"]):
                episodes, st = rollout(self.envs, self.agent, self.explore_rng, explore=self.explore)
                self.buffer.store_episodes(episodes)
                if self.count is not None:  # visits: every post-action state with the episode's own goal
                    self.count.update(episodes["ag"][:, 1:], episodes["g"])
                self._update_normalizers(episodes)
                self.env_steps += len(self.envs) * self.T
                self.episodes += len(self.envs)
                tr_succ.append(st["success"].mean())
                tr_paper.append(st.get("paper_success", np.array([np.nan])).mean())
                tr_rand.append(st["random_action_frac"])
                tr_act_abs.append(st["action_abs_mean"])
                tr_act_std.append(st["action_std"])

                for _ in range(cfg["updates_per_cycle"]):
                    batch = self.buffer.sample(self.batch_size)
                    m = self.agent.update({k: batch[k] for k in ("o", "o2", "g", "u", "r")})
                    for k, v in m.items():
                        acc[k].append(v)
                    acc["her_frac"].append(batch["her"].mean())
                    acc["batch_r"].append(batch["r"].mean())
                    if self.count is not None:
                        acc.setdefault("count_bonus", []).append(self.count.last_mean_bonus)
                self.agent.update_targets()

            if not all(math.isfinite(v) for v in (np.mean(acc["critic_loss"]), np.mean(acc["actor_loss"]))):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")

            test = evaluate(self.eval_envs, self.agent, cfg["eval"]["n_episodes"], epoch,
                            use_target=cfg["eval"]["use_target"])
            on, gn = self.agent.o_norm, self.agent.g_norm
            row = {
                "epoch": epoch, "env_steps": self.env_steps, "episodes": self.episodes,
                "wall_time_s": round(time.time() - t_start, 1),
                **test,
                "train/success_rate": float(np.mean(tr_succ)),
                "train/success_rate_paper": float(np.nanmean(tr_paper)) if not np.all(np.isnan(tr_paper)) else "",
                "train/random_action_frac": float(np.mean(tr_rand)),
                "train/action_abs_mean": float(np.mean(tr_act_abs)),
                "train/action_std": float(np.mean(tr_act_std)),
                **{f"train/{k}": float(np.mean(v)) for k, v in acc.items()},
                "replay/transitions": self.buffer.n_transitions,
                "norm/o_mean_abs": float(np.abs(on.mean).mean()), "norm/o_std_mean": float(on.std.mean()),
                "norm/o_std_min": float(on.std.min()), "norm/g_mean_abs": float(np.abs(gn.mean).mean()),
                "norm/g_std_mean": float(gn.std.mean()), "norm/g_std_min": float(gn.std.min()),
                "env/presolved_discarded": sum(e.n_presolved_discarded for e in self.envs),
                **({"count/n_cells": self.count.n_cells} if self.count is not None else {}),
                **({"env/demo_starts": sum(e.n_demo_starts for e in self.envs)}
                   if any(e.demo_state is not None for e in self.envs) else {}),
            }
            self.logger.log(row)
            print(f"[{self.run_dir.parent.name}/{self.run_dir.name}] epoch {epoch:3d} "
                  f"test_success {test['test/success_rate']:.3f}"
                  + (f" (paper thr {test['test/success_rate_paper']:.3f})" if "test/success_rate_paper" in test else "")
                  + f" critic_loss {row['train/critic_loss']:.4f} q {row['train/q']:.2f} "
                  f"t={row['wall_time_s']:.0f}s", flush=True)

            score = test.get("test/success_rate_paper", test["test/success_rate"])
            if score > self.best_success:
                self.best_success = score
                torch.save(self.agent.state_dict(), self.run_dir / "best_model.pt")
            self.wall_offset = time.time() - t_start
            last = epoch == cfg["epochs"] - 1
            if last or (epoch + 1) % cfg["checkpoint_every"] == 0:
                self._save_checkpoint(epoch + 1)

        torch.save(self.agent.state_dict(), self.run_dir / "final_model.pt")
        meta_path = self.run_dir / "metadata.json"
        meta = yaml.safe_load(meta_path.read_text()) if meta_path.exists() else {}
        meta.update({"finished": True, "total_wall_time_s": round(time.time() - t_start, 1),
                     "env_steps": self.env_steps, "best_test_success": self.best_success})
        write_json(meta_path, meta)
        if self.ckpt_path.exists() and not self.cfg.get("keep_final_checkpoint", False):
            self.ckpt_path.unlink()  # replay buffer is large; final/best models are kept

    # ------------------------------------------------------------------ checkpoints
    def _save_checkpoint(self, next_epoch):
        state = {
            "next_epoch": next_epoch, "env_steps": self.env_steps, "episodes": self.episodes,
            "wall_offset": self.wall_offset, "best_success": self.best_success,
            "agent": self.agent.state_dict(), "buffer": self.buffer.state_dict(),
            "rngs": {"explore": _rng_state(self.explore_rng), "buffer": _rng_state(self.buffer_rng),
                     "norm": _rng_state(self.norm_rng),
                     "envs": [_rng_state(e.unwrapped.np_random) for e in self.envs]},
            "presolved": [e.n_presolved_discarded for e in self.envs],
            "demo_rngs": [_rng_state(e.demo_rng) for e in self.envs],
            "count": self.count.state_dict() if self.count is not None else None,
        }
        tmp = self.ckpt_path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, self.ckpt_path)

    def _load_checkpoint(self):
        s = torch.load(self.ckpt_path, weights_only=False)
        self.start_epoch, self.env_steps, self.episodes = s["next_epoch"], s["env_steps"], s["episodes"]
        self.wall_offset, self.best_success = s["wall_offset"], s["best_success"]
        self.agent.load_state_dict(s["agent"])
        self.buffer.load_state_dict(s["buffer"])
        _set_rng_state(self.explore_rng, s["rngs"]["explore"])
        _set_rng_state(self.buffer_rng, s["rngs"]["buffer"])
        _set_rng_state(self.norm_rng, s["rngs"]["norm"])
        for e, st, n in zip(self.envs, s["rngs"]["envs"], s["presolved"]):
            _set_rng_state(e.unwrapped.np_random, st)
            e.n_presolved_discarded = n
        for e, st in zip(self.envs, s.get("demo_rngs") or []):
            _set_rng_state(e.demo_rng, st)
        if self.count is not None and s.get("count") is not None:
            self.count.load_state_dict(s["count"])
        print(f"resumed from {self.ckpt_path} at epoch {self.start_epoch}", flush=True)


def run_dir_for(cfg, task, out_root):
    return Path(out_root) / task / condition_name(cfg) / f"seed_{cfg['seed']}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. her.strategy=final epochs=50")
    p.add_argument("--out-root", default=str(REPO / "results" / "raw"))
    p.add_argument("--task", default=None, help="task name for the results path (default: config stem)")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    task = args.task or Path(args.config).stem
    run_dir = run_dir_for(cfg, task, args.out_root)
    if (run_dir / "metadata.json").exists():
        meta = json.loads((run_dir / "metadata.json").read_text())
        if meta.get("finished"):
            print(f"{run_dir} already finished; skipping (delete it to rerun)")
            return
    run_dir.mkdir(parents=True, exist_ok=True)
    # One process per run directory: a second launch of the same run exits instead of corrupting it.
    lock = open(run_dir / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"{run_dir} is being trained by another process; skipping")
        return
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    h = config_hash(cfg)
    if not (args.resume and (run_dir / "metadata.json").exists()):
        write_json(run_dir / "metadata.json", run_metadata(cfg, h))
    print(f"run_dir={run_dir} condition={condition_name(cfg)} config_hash={h}", flush=True)
    Trainer(cfg, run_dir, resume=args.resume).train()


if __name__ == "__main__":
    main()
