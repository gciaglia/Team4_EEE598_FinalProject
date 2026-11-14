"""Vectorised bit-flipping environment (paper Sec. 3.1, Fig. 1).

State and goal are n-bit vectors; action i flips bit i. The reward after a move is
-[s' != g] (0 only when the new state equals the goal), mirroring the Fetch convention
r_t = compute_reward(achieved_goal_{t+1}, g). Episodes last exactly n moves; an episode is a
success if the goal is reached at any timestep (paper Appendix A).
"""
import numpy as np


class BitFlipEnv:
    def __init__(self, n_bits, n_envs, seed=None):
        self.n, self.B = n_bits, n_envs
        self.T = n_bits
        self.dims = {"o": n_bits, "g": n_bits, "u": 1}
        self.n_actions = n_bits
        self.rng = np.random.default_rng(seed)
        self.s = np.zeros((n_envs, n_bits), np.uint8)
        self.g = np.zeros((n_envs, n_bits), np.uint8)

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.s = self.rng.integers(0, 2, (self.B, self.n), dtype=np.uint8)
        self.g = self.rng.integers(0, 2, (self.B, self.n), dtype=np.uint8)
        # Discard pre-solved start/goal pairs (as for the Fetch tasks, paper Appendix A).
        same = np.all(self.s == self.g, axis=1)
        while same.any():
            self.g[same] = self.rng.integers(0, 2, (same.sum(), self.n), dtype=np.uint8)
            same = np.all(self.s == self.g, axis=1)
        return self._obs()

    def step(self, actions):
        actions = np.asarray(actions, np.int64).reshape(-1)
        assert actions.shape == (self.B,) and actions.min() >= 0 and actions.max() < self.n
        self.s[np.arange(self.B), actions] ^= 1
        r = self.compute_reward(self.s, self.g)
        return self._obs(), r, r == 0

    def _obs(self):
        return {"observation": self.s.copy(), "achieved_goal": self.s.copy(), "desired_goal": self.g.copy()}

    @staticmethod
    def compute_reward(achieved_goal, desired_goal):
        return -np.any(achieved_goal != desired_goal, axis=-1).astype(np.float32)
