"""Bit-flipping environment and DQN mechanics (paper Fig. 1)."""
import numpy as np
import torch

from src.agents.dqn import DQN
from src.envs.bitflip import BitFlipEnv
from src.replay.her_buffer import HERReplayBuffer
from src.training.train_bitflip import rollout
from src.utils.config import load_config
from conftest import CONFIGS


def _cfg():
    return load_config(CONFIGS / "bitflip.yaml")


def test_step_flips_exactly_one_bit_and_reward():
    env = BitFlipEnv(8, 4, seed=0)
    obs = env.reset()
    s0 = obs["observation"].copy()
    obs, r, succ = env.step([0, 1, 2, 7])
    diff = obs["observation"] != s0
    assert np.array_equal(diff.sum(1), [1, 1, 1, 1])
    assert diff[0, 0] and diff[1, 1] and diff[2, 2] and diff[3, 7]
    np.testing.assert_array_equal(r, env.compute_reward(obs["observation"], obs["desired_goal"]))
    assert np.array_equal(succ, r == 0)


def test_reward_semantics():
    ag = np.array([[0, 1, 1], [0, 1, 1]], np.uint8)
    g = np.array([[0, 1, 1], [0, 1, 0]], np.uint8)
    np.testing.assert_array_equal(BitFlipEnv.compute_reward(ag, g), [0.0, -1.0])


def test_reset_discards_presolved_and_is_seeded():
    a, b = BitFlipEnv(3, 5000, seed=1), BitFlipEnv(3, 5000, seed=1)
    oa, ob = a.reset(), b.reset()
    assert not np.any(np.all(oa["observation"] == oa["desired_goal"], axis=1))
    np.testing.assert_array_equal(oa["desired_goal"], ob["desired_goal"])


def test_optimal_policy_solves_within_n_moves():
    """Flipping each differing bit once reaches the goal in <= n moves (so episodes of n moves suffice)."""
    env = BitFlipEnv(12, 64, seed=2)
    obs = env.reset()
    reached = np.zeros(64, bool)
    for _ in range(env.T):
        diff = obs["observation"] != obs["desired_goal"]
        a = np.where(diff.any(1), diff.argmax(1), 0)
        obs, _, succ = env.step(a)
        reached |= succ
    assert reached.all()


def test_dqn_actions_and_exploration():
    cfg = _cfg()
    agent = DQN(10, cfg)
    o = np.random.default_rng(0).integers(0, 2, (500, 10))
    a = agent.act(o, o[::-1].copy())
    assert a.shape == (500,) and a.min() >= 0 and a.max() < 10
    a2, is_rand = agent.explore(np.zeros(100000, np.int64), np.random.default_rng(0), 0.2)
    assert abs(is_rand.mean() - 0.2) < 0.01
    assert set(np.unique(a2[is_rand])) == set(range(10))


def test_dqn_targets_clipped_and_update_finite():
    cfg = _cfg()
    torch.manual_seed(0)
    agent = DQN(6, cfg)
    rng = np.random.default_rng(0)
    batch = {"o": rng.integers(0, 2, (128, 6)), "o2": rng.integers(0, 2, (128, 6)),
             "g": rng.integers(0, 2, (128, 6)), "u": rng.integers(0, 6, (128, 1)),
             "r": -rng.integers(0, 2, 128).astype(np.float32)}
    y = agent.compute_targets(*(torch.as_tensor(batch[k], dtype=torch.float32) for k in ("o2", "g", "r")))
    assert y.shape == (128,) and torch.isfinite(y).all()
    assert (y <= 0).all() and (y >= -1 / (1 - cfg["gamma"])).all()
    before = [p.clone() for p in agent.q_target.parameters()]
    for _ in range(5):
        m = agent.update(batch)
        assert all(np.isfinite(v) for v in m.values())
    assert all(torch.equal(a, b) for a, b in zip(before, agent.q_target.parameters()))
    agent.update_targets()
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.q_target.parameters()))


def test_her_final_relabel_gives_success_reward_on_bitflip():
    """With the final strategy, the last transition relabelled with its own final state gets reward 0."""
    cfg = _cfg()
    env = BitFlipEnv(20, 16, seed=3)
    agent = DQN(20, cfg)
    ep, _ = rollout(env, agent, np.random.default_rng(0), eps=1.0)
    buf = HERReplayBuffer(env.dims, env.T, 10_000, env.compute_reward, "final", 1,
                          np.random.default_rng(0), dtype=np.uint8)
    buf.store_episodes(ep)
    b = buf.sample(20000)
    her, t = b["her"], b["t"]
    np.testing.assert_array_equal(b["g"][her], ep["o"][b["ep"][her], env.T])
    last = her & (t == env.T - 1)
    assert last.any() and np.all(b["r"][last] == 0)
    np.testing.assert_array_equal(b["r"], env.compute_reward(b["ag2"], b["g"]))


def test_bitflip_seed_reproducibility():
    cfg = _cfg()

    def run(seed):
        torch.manual_seed(seed)
        env = BitFlipEnv(8, 4, seed=seed)
        return rollout(env, DQN(8, cfg), np.random.default_rng(seed), eps=0.2)[0]

    a, b = run(5), run(5)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
