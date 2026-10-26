"""HER goal-selection strategies (paper Sec. 4.5).

Episodes are stored as arrays with achieved goals ag[0..T] (ag[t] is achieved in state s_t)
and transitions t = 0..T-1 (s_t, u_t, s_{t+1}). A transition's reward is
r = compute_reward(ag[t+1], g).

Relabelling happens at sampling time: each sampled transition is relabelled with
probability k / (k + 1), giving the paper's ratio of k HER goals per original goal.
For ``final`` (k = 1) this is exactly the paper's "store every transition twice: once with
the original goal and once with the final achieved goal".

Each strategy returns, for every relabelled transition, (episode index, ag index) of its new goal.
"""
import numpy as np

STRATEGIES = ("none", "final", "future", "episode", "random")


def relabel_probability(strategy, k):
    if strategy == "none":
        return 0.0
    if strategy == "final":
        return 0.5
    return k / (k + 1.0)


def final_goal_index(t, T, rng):
    """g' = achieved goal of the final state s_T."""
    return np.full_like(t, T)


def future_goal_index(t, T, rng):
    """g' = achieved goal of a state observed after transition t: uniform over s_{t+1}..s_T."""
    return t + 1 + (rng.random(t.shape) * (T - t)).astype(np.int64)


def episode_goal_index(t, T, rng):
    """g' = achieved goal of any state s_0..s_T of the same episode."""
    return rng.integers(0, T + 1, size=t.shape)


def select_goals(strategy, ep_idx, t, T, n_episodes, rng):
    """Return (goal_episode_idx, goal_ag_idx) for the given transitions."""
    if strategy == "final":
        return ep_idx, final_goal_index(t, T, rng)
    if strategy == "future":
        return ep_idx, future_goal_index(t, T, rng)
    if strategy == "episode":
        return ep_idx, episode_goal_index(t, T, rng)
    if strategy == "random":  # any achieved goal from all experience in the buffer
        return rng.integers(0, n_episodes, size=t.shape), rng.integers(0, T + 1, size=t.shape)
    raise ValueError(f"unknown HER strategy {strategy!r}")
