"""Single-goal setting (paper Fig. 4): the goal is identical in every episode, in training and test."""
import numpy as np

from src.envs.factory import make_env
from src.utils.config import load_config
from conftest import CONFIGS


def test_goal_fixed_across_resets_and_steps_object_still_random():
    env = make_env(load_config(CONFIGS / "pick_place_single_goal.yaml"))
    goals, objs = [], []
    for s in range(20):
        obs, _ = env.reset(seed=s)
        goals.append(obs["desired_goal"])
        objs.append(obs["achieved_goal"])
        obs, r, *_ = env.step(env.action_space.sample())
        np.testing.assert_allclose(obs["desired_goal"], env.fixed_goal)
        assert r == env.compute_reward(obs["achieved_goal"][None], obs["desired_goal"][None])[0]
    np.testing.assert_allclose(np.array(goals), np.tile(env.fixed_goal, (20, 1)))
    assert np.array(objs)[:, :2].std(0).min() > 0.05          # object start is still randomised
    assert env.fixed_goal[2] > env.unwrapped.height_offset + 0.1  # pick-and-place goal is in the air


def test_single_goal_never_presolved_and_same_goal_for_all_tasks_offsets():
    for task in ("push", "slide"):
        env = make_env(load_config(CONFIGS / f"{task}_single_goal.yaml"))
        for s in range(30):
            obs, _ = env.reset(seed=s)
            assert np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]) > env._presolve_thr
        assert abs(env.fixed_goal[2] - env.unwrapped.height_offset) < 1e-9


def test_multi_goal_configs_unchanged():
    env = make_env(load_config(CONFIGS / "push.yaml"))
    assert env.fixed_goal is None
    goals = np.array([env.reset(seed=s)[0]["desired_goal"] for s in range(10)])
    assert goals[:, :2].std(0).min() > 0.02
