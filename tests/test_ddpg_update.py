import numpy as np
import torch

from conftest import synthetic_episodes
from src.agents.ddpg import DDPG
from src.replay.her_buffer import HERReplayBuffer
from src.utils.normalizer import Normalizer

DIMS = {"o": 25, "g": 3, "u": 4}


def _batch(n=128, seed=0):
    rng = np.random.default_rng(seed)
    return {"o": rng.standard_normal((n, 25)), "o2": rng.standard_normal((n, 25)),
            "g": rng.standard_normal((n, 3)), "u": rng.uniform(-1, 1, (n, 4)),
            "r": -rng.integers(0, 2, n).astype(np.float32)}


def test_actor_bounds(cfg):
    torch.manual_seed(0)
    agent = DDPG(DIMS, 1.0, cfg)
    with torch.no_grad():  # push the actor into saturation
        agent.actor.net[-1].weight.mul_(1000)
    o = np.random.default_rng(0).standard_normal((1000, 25)) * 50
    g = np.random.default_rng(1).standard_normal((1000, 3)) * 50
    for use_target in (False, True):
        a = agent.act(o, g, use_target=use_target)
        assert a.shape == (1000, 4) and np.all(np.abs(a) <= 1.0)
    u, _ = agent.explore(agent.act(o, g), np.random.default_rng(0), 0.2, 0.05)
    assert np.all(np.abs(u) <= 1.0)


def test_exploration_statistics(cfg):
    agent = DDPG(DIMS, 1.0, cfg)
    rng = np.random.default_rng(0)
    u, is_rand = agent.explore(np.zeros((200000, 4), np.float32), rng, 0.2, 0.05)
    assert abs(is_rand.mean() - 0.2) < 0.01
    assert abs(u[~is_rand].std() - 0.1) < 0.005  # 5% of range [-1, 1]
    assert abs(u[is_rand].std() - 2 / np.sqrt(12)) < 0.01  # uniform on [-1, 1]


def test_target_shapes_and_finiteness(cfg):
    torch.manual_seed(0)
    agent = DDPG(DIMS, 1.0, cfg)
    b = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in _batch().items()}
    y, q2 = agent.compute_targets(b["o2"], b["g"], b["r"].reshape(-1, 1))
    assert y.shape == (128, 1) and torch.isfinite(y).all()
    assert (y <= 0).all() and (y >= -1 / (1 - cfg["gamma"])).all()  # target clipping


def test_update_changes_params_and_targets_follow_polyak(cfg):
    torch.manual_seed(0)
    agent = DDPG(DIMS, 1.0, cfg)
    a0 = [p.clone() for p in agent.actor.parameters()]
    t0 = [p.clone() for p in agent.actor_target.parameters()]
    for i in range(5):
        m = agent.update(_batch(seed=i))
        assert all(np.isfinite(v) for v in m.values())
    assert any(not torch.equal(a, b) for a, b in zip(a0, agent.actor.parameters()))
    for t, p in zip(agent.actor_target.parameters(), t0):
        assert torch.equal(t, p), "targets only move in update_targets()"
    agent.update_targets()
    for t, told, p in zip(agent.actor_target.parameters(), t0, agent.actor.parameters()):
        torch.testing.assert_close(t, 0.95 * told + 0.05 * p)


def test_critic_learns_constant_target(cfg):
    """Sanity: with r = -1 everywhere the critic should move toward the fixed point -1/(1-gamma)."""
    torch.manual_seed(0)
    agent = DDPG(DIMS, 1.0, cfg)
    q_before = None
    for i in range(300):
        b = _batch(seed=i)
        b["r"][:] = -1
        m = agent.update(b)
        q_before = m["q"] if q_before is None else q_before
        if i % 10 == 0:
            agent.update_targets()
    assert m["q"] < q_before - 1.0


def test_normalizer():
    n = Normalizer(4, eps=0.01, clip=5.0)
    x = np.zeros((100, 4))
    x[:, 1] = 3.0                          # constant dimension
    x[:, 2] = 1e-9 * np.arange(100)        # near-constant
    x[:, 3] = np.random.default_rng(0).standard_normal(100) * 10
    n.update(x)
    out = n.normalize(x)
    assert np.all(np.isfinite(out)) and np.all(np.abs(out) <= 5.0)
    assert np.allclose(n.std[:3], 0.01)
    t = n.normalize(torch.as_tensor(x, dtype=torch.float32))
    assert torch.isfinite(t).all()
    m = Normalizer(4)
    m.load_state_dict(n.state_dict())
    np.testing.assert_allclose(m.mean, n.mean)
    np.testing.assert_allclose(m.std, n.std)


def test_seed_reproducibility(cfg):
    """Same seed -> identical initial rollout (env reset, network init, exploration noise)."""
    from src.envs.factory import make_env
    from src.training.rollout import rollout
    from src.utils.seeding import set_global_seeds

    def first_rollout(seed):
        set_global_seeds(seed)
        envs = [make_env(cfg) for _ in range(2)]
        for i, e in enumerate(envs):
            e.reset(seed=seed * 1000 + i)
        agent = DDPG(envs[0].dims, envs[0].max_u, cfg)
        ep, _ = rollout(envs, agent, np.random.default_rng(seed),
                        explore={"random_eps": 0.2, "noise_frac": 0.05})
        return ep

    a, b, c = first_rollout(7), first_rollout(7), first_rollout(8)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert not np.array_equal(a["g"], c["g"])
