"""Shaped reward for the Fig. 5 experiment: -|g - s'_object|^2, recomputed by HER like the sparse one."""
import numpy as np

from src.envs.factory import make_env
from src.replay.her_buffer import HERReplayBuffer
from src.utils.config import load_config
from conftest import CONFIGS


def test_shaped_reward_values_and_success_unchanged():
    env = make_env(load_config(CONFIGS / "push_shaped.yaml"))
    ag = np.array([[0.0, 0.0, 0.0], [0.3, 0.4, 0.0], [0.01, 0.0, 0.0]])
    g = np.zeros((3, 3))
    np.testing.assert_allclose(env.compute_reward(ag, g), [0.0, -0.25, -1e-4], rtol=1e-5)
    assert env.compute_reward(ag, g).dtype == np.float32
    # success predicate is still the sparse one
    np.testing.assert_array_equal(env.paper_success(ag, g), [1.0, 0.0, 1.0])


def test_shaped_reward_recomputed_after_relabel():
    env = make_env(load_config(CONFIGS / "push_shaped.yaml"))
    T, rng = env.T, np.random.default_rng(0)
    eps = {"o": rng.normal(size=(4, T + 1, env.dims["o"])), "ag": rng.normal(size=(4, T + 1, 3)),
           "g": rng.normal(size=(4, T, 3)), "u": rng.uniform(-1, 1, (4, T, 4))}
    buf = HERReplayBuffer(env.dims, T, 10_000, env.compute_reward, "future", 4, rng)
    buf.store_episodes(eps)
    b = buf.sample(4096)
    np.testing.assert_allclose(b["r"], -np.sum((b["ag2"] - b["g"]) ** 2, -1), rtol=1e-5, atol=1e-6)
    assert b["her"].any() and (~b["her"]).any()
