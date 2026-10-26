"""Running mean/std normaliser (paper: rescale to mean 0 / std 1, clip to [-5, 5])."""
import numpy as np
import torch


class Normalizer:
    def __init__(self, size, eps=0.01, clip=5.0):
        self.size, self.eps, self.clip = size, eps, clip
        self.sum = np.zeros(size, np.float64)
        self.sumsq = np.zeros(size, np.float64)
        self.count = 0
        self.mean = np.zeros(size, np.float32)
        self.std = np.ones(size, np.float32)
        self._sync_torch()

    def update(self, x):
        x = np.asarray(x, np.float64).reshape(-1, self.size)
        self.sum += x.sum(0)
        self.sumsq += np.square(x).sum(0)
        self.count += x.shape[0]
        mean = self.sum / self.count
        var = np.maximum(self.sumsq / self.count - np.square(mean), 0.0)
        # std floor: constant dimensions give std=eps instead of 0 -> no division by zero
        self.mean = mean.astype(np.float32)
        self.std = np.sqrt(np.maximum(self.eps ** 2, var)).astype(np.float32)
        self._sync_torch()

    def _sync_torch(self):
        self._mean_t = torch.as_tensor(self.mean)
        self._std_t = torch.as_tensor(self.std)

    def normalize(self, x):
        if isinstance(x, torch.Tensor):
            return torch.clamp((x - self._mean_t) / self._std_t, -self.clip, self.clip)
        return np.clip((x - self.mean) / self.std, -self.clip, self.clip)

    def state_dict(self):
        return {"sum": self.sum, "sumsq": self.sumsq, "count": self.count}

    def load_state_dict(self, d):
        self.sum, self.sumsq, self.count = d["sum"].copy(), d["sumsq"].copy(), d["count"]
        if self.count:
            self.update(np.zeros((0, self.size)))
