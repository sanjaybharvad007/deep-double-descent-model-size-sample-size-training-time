"""Small neural networks trained until they fit, for model-wise and epoch-wise curves."""
import numpy as np
import torch


class MLP(torch.nn.Module):
    def __init__(self, dim: int, width: int, classes: int, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.net = torch.nn.Sequential(torch.nn.Linear(dim, width), torch.nn.ReLU(), torch.nn.Linear(width, classes))

    def forward(self, x):
        return self.net(x)

    def n_parameters(self):
        return sum(p.numel() for p in self.parameters())


def train(X_train, y_train, X_test, y_test, width: int, steps: int = 4000, lr: float = 1e-2, seed: int = 0, weight_decay: float = 0.0, record_every: int = 0):
    """Full-batch Adam on cross-entropy. Returns the final train/test error and,
    if record_every > 0, the curve of both over training."""
    xa, ya = torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)
    xb, yb = torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long)
    model = MLP(xa.shape[1], width, int(max(ya.max(), yb.max())) + 1, seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    curve = []
