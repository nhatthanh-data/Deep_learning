"""MLP tuỳ biến số tầng ẩn / số nơ-ron mỗi tầng bằng torch.nn.Module."""
import torch.nn as nn

ACTS = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid}


class MLP(nn.Module):
    def __init__(self, hidden=(16, 16), in_dim=2, out_dim=1, activation="tanh"):
        super().__init__()
        dims, layers = [in_dim, *hidden], []
        for i in range(len(hidden)):
            layers += [nn.Linear(dims[i], dims[i + 1]), ACTS[activation]()]
        layers.append(nn.Linear(dims[-1], out_dim))     
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
