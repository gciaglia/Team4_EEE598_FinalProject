"""Lock-step rollouts of a batch of environments (one actor forward pass per timestep)."""
import numpy as np

from src.envs.factory import goal_distance


def rollout(envs, agent, rng=None, explore=None, use_target=False, seeds=None):
    """Run one full episode (T steps) in every env.

    explore: None for the deterministic policy, else dict(random_eps=..., noise_frac=...).
    seeds: optional per-env reset seeds (used for evaluation so every method sees the same goals).
    Returns (episodes, stats) where episodes holds o [B,T+1], ag [B,T+1], g [B,T], u [B,T].
    """
    B, T = len(envs), envs[0].T
    dims = envs[0].dims
    o = np.zeros((B, T + 1, dims["o"]), np.float32)
    ag = np.zeros((B, T + 1, dims["g"]), np.float32)
    g = np.zeros((B, T, dims["g"]), np.float32)
    u = np.zeros((B, T, dims["u"]), np.float32)
    rew = np.zeros((B, T), np.float32)
    success = np.zeros(B, np.float32)
    n_random = 0

    for i, env in enumerate(envs):
        obs, _ = env.reset(seed=None if seeds is None else int(seeds[i]))
        o[i, 0], ag[i, 0], g[i, :] = obs["observation"], obs["achieved_goal"], obs["desired_goal"]

    for t in range(T):
        act = agent.act(o[:, t], g[:, t], use_target=use_target)
        if explore is not None:
            act, is_random = agent.explore(act, rng, explore["random_eps"], explore["noise_frac"])
            n_random += int(is_random.sum())
        u[:, t] = act
        for i, env in enumerate(envs):
            obs, r, terminated, truncated, info = env.step(act[i])
            assert not terminated, "Fetch tasks never terminate"
            assert truncated == (t == T - 1), "episodes must last exactly T steps"
            o[i, t + 1], ag[i, t + 1] = obs["observation"], obs["achieved_goal"]
            assert np.array_equal(obs["desired_goal"].astype(np.float32), g[i, 0]), "goal must be fixed per episode"
            rew[i, t] = r
            if t == T - 1:
                success[i] = info["is_success"]

    final_dist = goal_distance(ag[:, T], g[:, T - 1])
    stats = {
        "success": success,                      # env-native predicate at the last step
        "final_dist": final_dist,
        "return": rew.sum(1),
        "random_action_frac": n_random / (B * T),
        "action_mean": float(u.mean()),
        "action_abs_mean": float(np.abs(u).mean()),
        "action_std": float(u.std()),
    }
    paper = envs[0].paper_success(ag[:, T], g[:, T - 1])
    if paper is not None:
        stats["paper_success"] = paper
    return {"o": o, "ag": ag, "g": g, "u": u}, stats
