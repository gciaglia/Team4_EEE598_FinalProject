"""Goal-conditioned DDPG (UVFA-style) as used in the HER paper."""
import copy

import numpy as np
import torch

from src.agents.networks import Actor, Critic
from src.utils.normalizer import Normalizer


class DDPG:
    def __init__(self, dims, max_u, cfg):
        self.dims, self.max_u = dims, max_u
        self.gamma = cfg["gamma"]
        self.polyak = cfg["polyak"]
        self.clip_target = cfg["clip_target"]
        # Upper clip is 0 for the sparse -1/0 reward. With the count-based bonus (<= alpha per step)
        # returns can be positive, so the upper bound becomes alpha / (1 - gamma).
        cb = cfg.get("count_based") or {}
        self.clip_hi = cb.get("alpha", 1.0) / (1.0 - self.gamma) if cb.get("enabled") else 0.0
        self.action_l2 = cfg["action_l2"]
        self.action_l2_mode = cfg["action_l2_mode"]
        assert self.action_l2_mode in ("preactivation", "action")
        # Bootstrapping is never masked: Fetch never terminates, and the paper discounts
        # episode-ending (time-limit) transitions with gamma like any other.
        assert cfg["bootstrap_on_truncation"], "only paper-style bootstrapping is implemented"

        in_dim = dims["o"] + dims["g"]
        self.actor = Actor(in_dim, dims["u"], cfg["hidden"], max_u)
        self.critic = Critic(in_dim, dims["u"], cfg["hidden"], max_u)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        for p in list(self.actor_target.parameters()) + list(self.critic_target.parameters()):
            p.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg["lr_actor"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg["lr_critic"])

        self.o_norm = Normalizer(dims["o"], cfg["norm_eps"], cfg["norm_clip"])
        self.g_norm = Normalizer(dims["g"], cfg["norm_eps"], cfg["norm_clip"])

    # ----- inputs
    def _inputs(self, o, g):
        return torch.cat([self.o_norm.normalize(o), self.g_norm.normalize(g)], dim=-1)

    @torch.no_grad()
    def act(self, o, g, use_target=False):
        net = self.actor_target if use_target else self.actor
        x = self._inputs(torch.as_tensor(o, dtype=torch.float32), torch.as_tensor(g, dtype=torch.float32))
        return net(x)[0].numpy()

    def explore(self, u, rng, random_eps, noise_frac):
        """Paper behavioural policy: w.p. random_eps a uniform random action, else pi + N(0, (noise_frac*range)^2)."""
        noise_std = noise_frac * 2 * self.max_u
        u = np.clip(u + noise_std * rng.standard_normal(u.shape), -self.max_u, self.max_u)
        random_u = rng.uniform(-self.max_u, self.max_u, u.shape)
        use_random = rng.random(u.shape[0]) < random_eps
        u[use_random] = random_u[use_random]
        return u.astype(np.float32), use_random

    # ----- learning
    def compute_targets(self, o2, g, r):
        with torch.no_grad():
            x2 = self._inputs(o2, g)
            a2, _ = self.actor_target(x2)
            q2 = self.critic_target(x2, a2)
            y = r + self.gamma * q2
            if self.clip_target:
                y = torch.clamp(y, -1.0 / (1.0 - self.gamma), self.clip_hi)
        return y, q2

    def update(self, batch):
        t = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in batch.items()}
        r = t["r"].reshape(-1, 1)
        y, q2 = self.compute_targets(t["o2"], t["g"], r)

        x = self._inputs(t["o"], t["g"])
        q = self.critic(x, t["u"])
        critic_loss = (q - y).pow(2).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        a, pre = self.actor(x)
        q_pi = self.critic(x, a)
        reg = pre.pow(2).mean() if self.action_l2_mode == "preactivation" else (a / self.max_u).pow(2).mean()
        actor_loss = -q_pi.mean() + self.action_l2 * reg
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
                "q": q.mean().item(), "q_pi": q_pi.mean().item(), "target_q": y.mean().item(),
                "target_q_unclipped_max": (r + self.gamma * q2).max().item(), "action_reg": reg.item()}

    @torch.no_grad()
    def update_targets(self):
        for net, targ in ((self.actor, self.actor_target), (self.critic, self.critic_target)):
            for p, pt in zip(net.parameters(), targ.parameters()):
                pt.mul_(self.polyak).add_((1.0 - self.polyak) * p)

    # ----- persistence
    def state_dict(self):
        return {k: getattr(self, k).state_dict() for k in
                ("actor", "critic", "actor_target", "critic_target", "actor_opt", "critic_opt",
                 "o_norm", "g_norm")}

    def load_state_dict(self, d):
        for k, v in d.items():
            getattr(self, k).load_state_dict(v)
