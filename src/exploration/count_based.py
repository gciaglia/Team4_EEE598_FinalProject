"""Count-based exploration baseline (paper Sec. 4.2, footnote 6).

"We discretize the state space and use an intrinsic reward of the form alpha / sqrt(N), where alpha is
a hyperparameter and N is the number of times the given state was visited. ... We take the relative
position of the box and the target and then discretize every coordinate using a grid with a stepsize
beta." The paper's best setting, which it reports, is alpha = 1 and beta = 1 cm.

Implementation choices (not specified in the paper):
- A "visit" is every post-action state of every training episode, with the episode's own goal:
  cell(ag_{t+1} - g). Counts are kept for the whole run (no decay), with exact counts in a hash table.
- The bonus is computed when a minibatch is sampled, from the counts at that time, so old replay
  data gets the current (smaller) bonus. A cell never visited gets N = 1, which only matters for
  relabelled goals when HER is combined with counts.
- Total reward = env reward (-1/0) + alpha / sqrt(N), so it lies in [-1, alpha]; DDPG's target clip
  is widened to [-1/(1-gamma), alpha/(1-gamma)] accordingly.
"""
import numpy as np

_OFF = 1 << 20          # per-axis offset so cell indices in [-2^20, 2^20) pack into 21 bits
_SHIFT = 21


class CountBonus:
    def __init__(self, alpha=1.0, beta=0.01):
        self.alpha, self.beta = float(alpha), float(beta)
        self.keys = np.zeros(0, np.int64)     # sorted unique cell keys
        self.counts = np.zeros(0, np.int64)
        self.last_mean_bonus = 0.0

    def cell_keys(self, achieved_goal, goal):
        rel = np.asarray(achieved_goal, np.float64) - np.asarray(goal, np.float64)
        c = np.floor(rel / self.beta).astype(np.int64).reshape(-1, rel.shape[-1])
        assert c.shape[1] == 3 and np.all(np.abs(c) < _OFF), "relative position out of the hashable range"
        c = c + _OFF
        return (c[:, 0] << (2 * _SHIFT)) | (c[:, 1] << _SHIFT) | c[:, 2]

    def update(self, achieved_goal, goal):
        """Add one visit for every (achieved_goal, goal) pair (any leading shape)."""
        new_keys, new_counts = np.unique(self.cell_keys(achieved_goal, goal), return_counts=True)
        keys = np.concatenate([self.keys, new_keys])
        counts = np.concatenate([self.counts, new_counts])
        self.keys, inv = np.unique(keys, return_inverse=True)
        self.counts = np.bincount(inv, weights=counts).astype(np.int64)

    def visits(self, achieved_goal, goal):
        k = self.cell_keys(achieved_goal, goal)
        if self.keys.size == 0:
            return np.zeros(k.shape, np.int64)
        i = np.clip(np.searchsorted(self.keys, k), 0, self.keys.size - 1)
        return np.where(self.keys[i] == k, self.counts[i], 0)

    def bonus(self, achieved_goal, goal):
        b = (self.alpha / np.sqrt(np.maximum(self.visits(achieved_goal, goal), 1))).astype(np.float32)
        self.last_mean_bonus = float(b.mean())
        return b.reshape(np.shape(achieved_goal)[:-1])

    @property
    def n_cells(self):
        return int(self.keys.size)

    def state_dict(self):
        return {"keys": self.keys.copy(), "counts": self.counts.copy(), "alpha": self.alpha, "beta": self.beta}

    def load_state_dict(self, d):
        self.keys, self.counts = d["keys"].copy(), d["counts"].copy()
        self.alpha, self.beta = d["alpha"], d["beta"]
