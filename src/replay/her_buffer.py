"""Episodic FIFO replay buffer with hindsight goal relabelling at sampling time."""
import numpy as np

from src.replay.strategies import STRATEGIES, relabel_probability, select_goals


class HERReplayBuffer:
    def __init__(self, dims, T, size_in_transitions, reward_fn, strategy="future", k=4, rng=None,
                 dtype=np.float32):
        """dtype: storage type of o/ag/g (uint8 for bit-flipping keeps a 10^6 buffer small)."""
        assert strategy in STRATEGIES, strategy
        self.T, self.dims = T, dims
        self.max_episodes = size_in_transitions // T
        self.reward_fn = reward_fn
        self.strategy, self.k = strategy, k
        self.relabel_p = relabel_probability(strategy, k)
        self.rng = rng if rng is not None else np.random.default_rng()
        n = self.max_episodes
        self.o = np.zeros((n, T + 1, dims["o"]), dtype)
        self.ag = np.zeros((n, T + 1, dims["g"]), dtype)
        self.g = np.zeros((n, T, dims["g"]), dtype)
        self.u = np.zeros((n, T, dims["u"]), np.float32)
        self.n_stored = 0   # episodes currently held
        self.ptr = 0        # next slot to overwrite (FIFO)

    @property
    def n_transitions(self):
        return self.n_stored * self.T

    def store_episodes(self, ep):
        """ep: dict with o [B,T+1,do], ag [B,T+1,dg], g [B,T,dg], u [B,T,du]."""
        B = ep["u"].shape[0]
        idx = (self.ptr + np.arange(B)) % self.max_episodes
        for key in ("o", "ag", "g", "u"):
            getattr(self, key)[idx] = ep[key]
        self.ptr = (self.ptr + B) % self.max_episodes
        self.n_stored = min(self.n_stored + B, self.max_episodes)

    def sample(self, batch_size):
        return sample_transitions(
            {"o": self.o[:self.n_stored], "ag": self.ag[:self.n_stored],
             "g": self.g[:self.n_stored], "u": self.u[:self.n_stored]},
            batch_size, self.strategy, self.relabel_p, self.reward_fn, self.rng)

    def state_dict(self):
        n = self.n_stored
        return {"o": self.o[:n], "ag": self.ag[:n], "g": self.g[:n], "u": self.u[:n],
                "n_stored": n, "ptr": self.ptr}

    def load_state_dict(self, d):
        n = d["n_stored"]
        for key in ("o", "ag", "g", "u"):
            getattr(self, key)[:n] = d[key]
        self.n_stored, self.ptr = n, d["ptr"]


def sample_transitions(episodes, batch_size, strategy, relabel_p, reward_fn, rng):
    """Uniformly sample transitions, relabel a fraction relabel_p of them, recompute rewards.

    Only goal-dependent fields (g, r) are ever modified; o, o2, ag, ag2 and u are the
    physically experienced transition.
    """
    n_ep, T = episodes["u"].shape[:2]
    ep = rng.integers(0, n_ep, size=batch_size)
    t = rng.integers(0, T, size=batch_size)
    batch = {
        "o": episodes["o"][ep, t], "o2": episodes["o"][ep, t + 1],
        "ag": episodes["ag"][ep, t], "ag2": episodes["ag"][ep, t + 1],
        "u": episodes["u"][ep, t], "g": episodes["g"][ep, t].copy(),
        "t": t, "ep": ep,
    }
    her = rng.random(batch_size) < relabel_p
    batch["goal_t"] = np.full(batch_size, -1)  # ag index of the relabelled goal (-1: original goal)
    if her.any():
        g_ep, g_t = select_goals(strategy, ep[her], t[her], T, n_ep, rng)
        batch["g"][her] = episodes["ag"][g_ep, g_t]
        batch["goal_t"][her] = g_t
    batch["her"] = her
    batch["r"] = reward_fn(batch["ag2"], batch["g"])
    return batch
