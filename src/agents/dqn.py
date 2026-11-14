"""Goal-conditioned DQN for the bit-flipping experiment (paper Sec. 2.2, 3.1, Appendix A).

Shares the DDPG setup where the paper says "all other hyperparameters are the same":
input normalisation, Adam lr 1e-3, gamma 0.98 on every transition, target clipping to
[-1/(1-gamma), 0], and a Polyak-averaged target network updated once per cycle.
"""
import copy

import numpy as np
import torch

from src.agents.networks import mlp
from src.utils.normalizer import Normalizer


class DQN:
    def __init__(self, n_bits, cfg):
        self.n_actions = n_bits
        self.gamma = cfg["gamma"]
        self.polyak = cfg["polyak"]
        self.clip_target = cfg["clip_target"]
        self.q = mlp(2 * n_bits, cfg["hidden"], n_bits)
        self.q_target = copy.deepcopy(self.q)
        for p in self.q_target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg["lr_critic"])
        self.o_norm = Normalizer(n_bits, cfg["norm_eps"], cfg["norm_clip"])
        self.g_norm = Normalizer(n_bits, cfg["norm_eps"], cfg["norm_clip"])

    def _inputs(self, o, g):
        return torch.cat([self.o_norm.normalize(o), self.g_norm.normalize(g)], dim=-1)

    @torch.no_grad()
    def act(self, o, g, use_target=False):
        net = self.q_target if use_target else self.q
        x = self._inputs(torch.as_tensor(o, dtype=torch.float32), torch.as_tensor(g, dtype=torch.float32))
        return net(x).argmax(dim=1).numpy()

    def explore(self, a, rng, eps):
        """epsilon-greedy: with probability eps replace the greedy action by a uniform random one."""
        a = a.copy()
        use_random = rng.random(a.shape[0]) < eps
        a[use_random] = rng.integers(0, self.n_actions, use_random.sum())
        return a, use_random

    def compute_targets(self, o2, g, r):
        with torch.no_grad():
            q2 = self.q_target(self._inputs(o2, g)).max(dim=1).values
            y = r + self.gamma * q2  # no terminal masking: gamma on every transition, as in the paper
            if self.clip_target:
                y = torch.clamp(y, -1.0 / (1.0 - self.gamma), 0.0)
        return y

    def update(self, batch):
        t = {k: torch.as_tensor(batch[k], dtype=torch.float32) for k in ("o", "o2", "g", "r")}
        a = torch.as_tensor(batch["u"], dtype=torch.int64).reshape(-1)
        y = self.compute_targets(t["o2"], t["g"], t["r"])
        q = self.q(self._inputs(t["o"], t["g"])).gather(1, a[:, None]).squeeze(1)
        loss = (q - y).pow(2).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return {"q_loss": loss.item(), "q": q.mean().item(), "target_q": y.mean().item()}

    @torch.no_grad()
    def update_targets(self):
        for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
            pt.mul_(self.polyak).add_((1.0 - self.polyak) * p)

    def state_dict(self):
        return {k: getattr(self, k).state_dict() for k in ("q", "q_target", "opt", "o_norm", "g_norm")}

    def load_state_dict(self, d):
        for k, v in d.items():
            getattr(self, k).load_state_dict(v)
