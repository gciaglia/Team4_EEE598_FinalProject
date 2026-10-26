"""Reward semantics: sparse binary -1/0 from the env's own compute_reward."""
import numpy as np


def test_reward_recompute(push_env):
    thr = push_env.env_threshold
    ag = np.zeros((4, 3), np.float32)
    dg = np.array([[0, 0, 0], [thr * 0.99, 0, 0], [thr * 1.01, 0, 0], [0.3, 0.2, 0.1]], np.float32)
    np.testing.assert_array_equal(push_env.compute_reward(ag, dg), [0, 0, -1, -1])


def test_env_reward_matches_recompute(push_env):
    obs, _ = push_env.reset(seed=3)
    for _ in range(10):
        obs, r, *_ = push_env.step(push_env.action_space.sample())
        assert r == push_env.compute_reward(obs["achieved_goal"][None], obs["desired_goal"][None])[0]


def test_paper_threshold_metric(push_env):
    ag = np.zeros((2, 3))
    dg = np.array([[0.06, 0, 0], [0.08, 0, 0]])
    np.testing.assert_array_equal(push_env.paper_success(ag, dg), [1, 0])  # 7 cm for Push


def test_presolved_goals_discarded(push_env):
    for s in range(30):
        obs, _ = push_env.reset(seed=s)
        assert np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]) > 0.07
