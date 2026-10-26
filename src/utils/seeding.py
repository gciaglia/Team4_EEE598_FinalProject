import random

import numpy as np
import torch


def set_global_seeds(seed, torch_threads=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    return np.random.default_rng(seed)
