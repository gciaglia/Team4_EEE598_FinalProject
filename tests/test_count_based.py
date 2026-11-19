"""Count-based exploration baseline (paper footnote 6): bonus alpha / sqrt(N) over 1 cm cells of
the box position relative to the target."""
import numpy as np
import torch

from src.agents.ddpg import DDPG
from src.exploration.count_based import CountBonus
from src.utils.config import condition_name, load_config
from conftest import CONFIGS


def test_cells_counts_and_bonus():
    cb = CountBonus(alpha=1.0, beta=0.01)
    g = np.zeros(3)
    a = np.array([0.0012, 0.0, 0.0])          # same 1 cm cell as a2
    a2 = np.array([0.0089, 0.0049, 0.0001])
    b = np.array([0.0105, 0.0, 0.0])          # next cell along x
    c = np.array([-0.0005, 0.0, 0.0])         # negative side: floor -> cell -1
    cb.update(np.stack([a, a2, a, a, b]), np.tile(g, (5, 1)))
    np.testing.assert_array_equal(cb.visits(np.stack([a, b, c]), np.tile(g, (3, 1))), [4, 1, 0])
    np.testing.assert_allclose(cb.bonus(np.stack([a, b, c]), np.tile(g, (3, 1))), [0.5, 1.0, 1.0])
    assert cb.n_cells == 2
    # relative position: shifting box and goal together lands in the same cell
    np.testing.assert_array_equal(cb.visits(a[None] + 0.5, g[None] + 0.5), [4])


def test_update_accumulates_and_state_roundtrip():
    rng = np.random.default_rng(0)
    cb = CountBonus(0.5, 0.02)
    ag, g = rng.uniform(-0.3, 0.3, (16, 50, 3)), rng.uniform(-0.3, 0.3, (16, 50, 3))
    cb.update(ag, g)
    cb.update(ag, g)
    v = cb.visits(ag.reshape(-1, 3), g.reshape(-1, 3))
    assert v.min() >= 2 and v.sum() >= 2 * ag.shape[0] * ag.shape[1]
    assert cb.bonus(ag, g).shape == (16, 50) and cb.bonus(ag, g).max() <= 0.5 / np.sqrt(2) + 1e-6
    cb2 = CountBonus()
    cb2.load_state_dict(cb.state_dict())
    np.testing.assert_array_equal(cb2.visits(ag.reshape(-1, 3), g.reshape(-1, 3)), v)
    assert cb2.alpha == 0.5 and cb2.beta == 0.02


def test_condition_name_and_target_clip_range():
    cfg = load_config(CONFIGS / "push.yaml", ["her.strategy=none", "count_based.enabled=true"])
    assert condition_name(cfg) == "ddpg_count"
    assert condition_name(load_config(CONFIGS / "push.yaml", ["her.strategy=none"])) == "ddpg"
    torch.manual_seed(0)
    agent = DDPG({"o": 25, "g": 3, "u": 4}, 1.0, cfg)
    assert agent.clip_hi == 1.0 / (1 - cfg["gamma"])
    r = torch.ones(64, 1)  # max bonus, no env reward: positive targets must survive the clip
    y, _ = agent.compute_targets(torch.zeros(64, 25), torch.zeros(64, 3), r)
    assert (y > 0).all() and (y <= agent.clip_hi).all()
    assert DDPG({"o": 25, "g": 3, "u": 4}, 1.0, load_config(CONFIGS / "push.yaml")).clip_hi == 0.0
