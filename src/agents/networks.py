"""Actor / critic MLPs: 3 x 64 ReLU (paper Appendix A)."""
import torch
import torch.nn as nn


def mlp(in_dim, hidden, out_dim):
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    net = nn.Sequential(*layers)
    for m in net:
        if isinstance(m, nn.Linear):  # Glorot-uniform, as tf.layers.dense in the original TF code
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return net


class Actor(nn.Module):
    """pi(o||g) = max_u * tanh(MLP(o||g)). Also returns the tanh pre-activation."""

    def __init__(self, in_dim, act_dim, hidden, max_u):
        super().__init__()
        self.net = mlp(in_dim, hidden, act_dim)
        self.max_u = max_u

    def forward(self, x):
        pre = self.net(x)
        return self.max_u * torch.tanh(pre), pre


class Critic(nn.Module):
    """Q(o||g, a): the action (scaled by 1/max_u) is concatenated at the input layer."""

    def __init__(self, in_dim, act_dim, hidden, max_u):
        super().__init__()
        self.net = mlp(in_dim + act_dim, hidden, 1)
        self.max_u = max_u

    def forward(self, x, a):
        return self.net(torch.cat([x, a / self.max_u], dim=-1))
