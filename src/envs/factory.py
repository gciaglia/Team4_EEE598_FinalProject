"""Thin adapter over Gymnasium-Robotics Fetch environments.

Exposes the pieces DDPG+HER needs (observation/goal dims, action bounds, horizon,
the environment's own compute_reward, success flags) without re-implementing any
reward logic: HER recomputes rewards through ``compute_reward`` exactly as the env does.
"""
import logging
import warnings

warnings.filterwarnings("ignore", message=".*AdroitHand.*")
logging.getLogger("gymnasium_robotics").setLevel(logging.ERROR)

import gymnasium as gym  # noqa: E402
import gymnasium_robotics  # noqa: E402
import numpy as np  # noqa: E402

gym.register_envs(gymnasium_robotics)

MAX_PRESOLVED_RESAMPLES = 100


def goal_distance(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1)


class GoalEnv:
    def __init__(self, env_id, discard_presolved_goals=True, paper_success_threshold=None,
                 render_mode=None, n_substeps=None, distance_threshold=None, reward="sparse",
                 fixed_goal_offset=None):
        self.env = gym.make(env_id, render_mode=render_mode)
        self.unwrapped = self.env.unwrapped
        # Optional overrides for the paper-environment follow-up (the Fetch constructors hard-code
        # both values). They are applied after construction, so only the one-off settling steps at
        # model load use the default substeps; every reset and step uses the override.
        if n_substeps is not None:
            self.unwrapped.n_substeps = int(n_substeps)
        if distance_threshold is not None:
            self.unwrapped.distance_threshold = float(distance_threshold)
        assert self.unwrapped.reward_type == "sparse", "paper uses sparse binary rewards"
        self.env_id = env_id
        # Training reward. "sparse" is the env's own -[d > threshold]. "shaped_l2" is the paper's
        # Sec. 4.4 / Fig. 5 reward r(s, a, g) = -|g - s'_object|^2 (lambda = 0, p = 2, the best of
        # the shaped rewards the paper tried). Success is always measured with the sparse predicate.
        assert reward in ("sparse", "shaped_l2"), reward
        self.reward = reward
        self.T = self.env.spec.max_episode_steps
        self.action_space = self.env.action_space
        self.max_u = float(self.action_space.high[0])
        assert np.allclose(self.action_space.high, self.max_u)
        assert np.allclose(self.action_space.low, -self.max_u)
        self.env_threshold = float(self.unwrapped.distance_threshold)
        self.paper_threshold = paper_success_threshold
        self.discard_presolved_goals = discard_presolved_goals
        # A start counts as pre-solved under the stricter of the two success predicates we report.
        self._presolve_thr = max(self.env_threshold, paper_success_threshold or 0.0)
        # Single-goal setting (paper Sec. 4.3, Fig. 4): every episode uses the same goal. The goal is
        # given as an offset from the centre of the env's goal distribution (initial gripper xy +
        # target_offset, at the object's resting height), so it lies inside the normal goal range.
        self.fixed_goal = None
        if fixed_goal_offset is not None:
            u = self.unwrapped
            centre = np.r_[u.initial_gripper_xpos[:2] + np.broadcast_to(u.target_offset, (3,))[:2], u.height_offset]
            self.fixed_goal = (centre + np.asarray(fixed_goal_offset, dtype=np.float64)).astype(np.float64)
        obs, _ = self.reset(seed=0)
        self.n_presolved_discarded = 0
        self.dims = {"o": obs["observation"].shape[0], "g": obs["desired_goal"].shape[0],
                     "u": self.action_space.shape[0]}
        self.n_presolved_discarded = 0

    def _apply_fixed_goal(self, obs):
        if self.fixed_goal is None:
            return obs
        self.unwrapped.goal = self.fixed_goal.copy()
        return self.unwrapped._get_obs()

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        obs = self._apply_fixed_goal(obs)
        if self.discard_presolved_goals:
            for _ in range(MAX_PRESOLVED_RESAMPLES):
                if goal_distance(obs["achieved_goal"], obs["desired_goal"]) > self._presolve_thr:
                    break
                self.n_presolved_discarded += 1
                obs, info = self.env.reset()  # continue the seeded RNG stream
                obs = self._apply_fixed_goal(obs)
        return obs, info

    def step(self, action):
        return self.env.step(action)

    def compute_reward(self, achieved_goal, desired_goal):
        """Vectorised training reward. Sparse: the env's own (-1 not reached, 0 reached).
        shaped_l2: -||achieved_goal - desired_goal||^2, achieved_goal being the object position after
        the action (paper Fig. 5)."""
        if self.reward == "shaped_l2":
            return -(goal_distance(achieved_goal, desired_goal) ** 2).astype(np.float32)
        return self.unwrapped.compute_reward(achieved_goal, desired_goal, None).astype(np.float32)

    def paper_success(self, achieved_goal, desired_goal):
        if self.paper_threshold is None:
            return None
        return (goal_distance(achieved_goal, desired_goal) < self.paper_threshold).astype(np.float32)

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


def make_env(cfg, render_mode=None):
    return GoalEnv(cfg["env_id"], cfg.get("discard_presolved_goals", True),
                   cfg.get("paper_success_threshold"), render_mode=render_mode,
                   n_substeps=cfg.get("n_substeps"), distance_threshold=cfg.get("distance_threshold"),
                   reward=cfg.get("reward", "sparse"), fixed_goal_offset=cfg.get("fixed_goal_offset"))
