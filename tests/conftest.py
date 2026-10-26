import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="session")
def push_env():
    from src.envs.factory import make_env
    return make_env(load_config(CONFIGS / "push.yaml"))


@pytest.fixture
def cfg():
    return load_config(CONFIGS / "push.yaml")


def synthetic_episodes(n_ep=6, T=50, do=25, dg=3, du=4, seed=0):
    """Episodes whose achieved goal encodes (episode, timestep) so indices are recoverable."""
    rng = np.random.default_rng(seed)
    ag = np.zeros((n_ep, T + 1, dg), np.float32)
    ag[:, :, 0] = np.arange(n_ep)[:, None]
    ag[:, :, 1] = np.arange(T + 1)[None, :]
    return {"o": rng.standard_normal((n_ep, T + 1, do)).astype(np.float32), "ag": ag,
            "g": np.full((n_ep, T, dg), 1000.0, np.float32),
            "u": rng.uniform(-1, 1, (n_ep, T, du)).astype(np.float32)}
