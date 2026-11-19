"""Pick-and-place demonstration start state (paper Sec. 4.1): half of the training episodes start
from one recorded state with the box grasped; test episodes never do."""
import numpy as np

from src.envs.factory import make_env
from src.utils.config import load_config
from conftest import CONFIGS

CFG = CONFIGS / "pick_place_single_goal_demo.yaml"


def _grasped(obs, env):
    return obs["achieved_goal"][2] > env.unwrapped.height_offset + 0.04


def test_half_of_training_resets_start_grasped_and_box_stays_in_hand():
    env = make_env(load_config(CFG), training=True)
    starts = []
    for s in range(200):
        obs, _ = env.reset(seed=s)
        starts.append(_grasped(obs, env))
        if starts[-1] and s < 40:
            np.testing.assert_allclose(obs["achieved_goal"], env.demo_state["qpos"][-7:-4], atol=1e-6)
            for _ in range(5):  # lift: the box must follow the gripper
                obs, *_ = env.step(np.array([0.0, 0.0, 1.0, -1.0], np.float32))
            assert obs["achieved_goal"][2] > env.unwrapped.height_offset + 0.1
        np.testing.assert_allclose(obs["desired_goal"], env.fixed_goal)  # goal unaffected
    assert 0.4 < np.mean(starts) < 0.6


def test_eval_env_never_uses_demo_state():
    env = make_env(load_config(CFG))  # training=False, as for the evaluation envs
    assert env.demo_state is None
    assert not any(_grasped(env.reset(seed=s)[0], env) for s in range(50))


def test_demo_starts_are_seeded():
    a, b = make_env(load_config(CFG), training=True), make_env(load_config(CFG), training=True)
    sa = [_grasped(a.reset(seed=s)[0], a) for s in range(30)]
    sb = [_grasped(b.reset(seed=s)[0], b) for s in range(30)]
    assert sa == sb
