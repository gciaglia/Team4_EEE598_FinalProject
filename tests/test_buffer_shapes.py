import numpy as np

from conftest import synthetic_episodes
from src.replay.her_buffer import HERReplayBuffer

T = 50


def test_buffer_shapes(push_env):
    dims = push_env.dims
    assert dims == {"o": 25, "g": 3, "u": 4}
    buf = HERReplayBuffer(dims, T, 10_000, push_env.compute_reward, "future", 4, np.random.default_rng(0))
    buf.store_episodes(synthetic_episodes(n_ep=5, T=T))
    b = buf.sample(256)
    expect = {"o": (256, 25), "o2": (256, 25), "ag": (256, 3), "ag2": (256, 3), "g": (256, 3),
              "u": (256, 4), "r": (256,), "her": (256,), "t": (256,)}
    for k, s in expect.items():
        assert b[k].shape == s, k
    assert set(np.unique(b["r"])) <= {-1.0, 0.0}
    assert buf.max_episodes == 10_000 // T
