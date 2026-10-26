"""HER strategy correctness and relabelling invariance."""
import numpy as np
import pytest

from conftest import synthetic_episodes
from src.replay.her_buffer import HERReplayBuffer, sample_transitions
from src.replay.strategies import future_goal_index, relabel_probability

T = 50


def reward_fn(ag, g):
    return -(np.linalg.norm(ag - g, axis=-1) > 0.05).astype(np.float32)


def _sample(strategy, k=4, n=20000, seed=1):
    eps = synthetic_episodes(T=T)
    rng = np.random.default_rng(seed)
    return eps, sample_transitions(eps, n, strategy, relabel_probability(strategy, k), reward_fn, rng)


def test_final_strategy():
    eps, b = _sample("final")
    her = b["her"]
    assert her.any()
    np.testing.assert_array_equal(b["goal_t"][her], T)
    np.testing.assert_array_equal(b["g"][her], eps["ag"][b["ep"][her], T])  # final achieved goal
    assert abs(her.mean() - 0.5) < 0.02  # stored once with original goal, once with final goal


def test_future_strategy():
    eps, b = _sample("future", k=4)
    her = b["her"]
    assert np.all(b["goal_t"][her] > b["t"][her]), "future goal must come strictly after transition t"
    assert np.all(b["goal_t"][her] <= T)
    # goal belongs to the same episode (ag[:, :, 0] encodes the episode index)
    np.testing.assert_array_equal(b["g"][her][:, 0], b["ep"][her])
    np.testing.assert_array_equal(b["g"][her][:, 1], b["goal_t"][her])
    assert abs(her.mean() - 0.8) < 0.02  # k / (k + 1)


def test_future_index_covers_range():
    rng = np.random.default_rng(0)
    t = np.full(100000, T - 1)
    np.testing.assert_array_equal(np.unique(future_goal_index(t, T, rng)), [T])
    t = np.zeros(100000, np.int64)
    idx = future_goal_index(t, T, rng)
    assert idx.min() == 1 and idx.max() == T


def test_episode_and_random_strategies():
    eps, b = _sample("episode")
    her = b["her"]
    np.testing.assert_array_equal(b["g"][her][:, 0], b["ep"][her])
    assert b["goal_t"][her].min() == 0 and b["goal_t"][her].max() == T
    eps, b = _sample("random")
    her = b["her"]
    assert (b["g"][her][:, 0] != b["ep"][her]).any(), "random goals come from other episodes too"


def test_no_her_keeps_original_goals():
    eps, b = _sample("none")
    assert not b["her"].any()
    np.testing.assert_array_equal(b["g"], eps["g"][b["ep"], b["t"]])


@pytest.mark.parametrize("strategy", ["final", "future", "episode", "random"])
def test_relabel_invariance(strategy):
    """Relabelling only touches goal-dependent fields; physics (o, o2, ag, ag2) and action are unchanged."""
    eps, b = _sample(strategy)
    ep, t = b["ep"], b["t"]
    np.testing.assert_array_equal(b["o"], eps["o"][ep, t])
    np.testing.assert_array_equal(b["o2"], eps["o"][ep, t + 1])
    np.testing.assert_array_equal(b["ag"], eps["ag"][ep, t])
    np.testing.assert_array_equal(b["ag2"], eps["ag"][ep, t + 1])
    np.testing.assert_array_equal(b["u"], eps["u"][ep, t])
    np.testing.assert_array_equal(b["g"][~b["her"]], eps["g"][ep, t][~b["her"]])
    assert eps["g"].max() == 1000.0  # stored episodes were not mutated in place


@pytest.mark.parametrize("strategy", ["final", "future"])
def test_rewards_recomputed_for_relabelled_goal(strategy):
    eps, b = _sample(strategy)
    np.testing.assert_array_equal(b["r"], reward_fn(b["ag2"], b["g"]))
    # relabelled with the next achieved goal -> reward 0 ; original (unreachable) goal -> -1
    hit = b["her"] & (b["goal_t"] == b["t"] + 1)
    assert hit.any() and np.all(b["r"][hit] == 0)
    assert np.all(b["r"][~b["her"]] == -1)


def test_buffer_fifo_wraparound():
    dims = {"o": 25, "g": 3, "u": 4}
    buf = HERReplayBuffer(dims, T, size_in_transitions=4 * T, reward_fn=reward_fn, strategy="future")
    for i in range(3):
        e = synthetic_episodes(n_ep=2, T=T, seed=i)
        e["u"][:] = i
        buf.store_episodes(e)
    assert buf.n_stored == 4 and buf.n_transitions == 4 * T
    assert sorted(np.unique(buf.u[:, 0, 0])) == [1.0, 2.0]  # oldest batch (0) evicted
