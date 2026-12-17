"""Small neural networks trained until they fit, for model-wise and epoch-wise curves."""
import numpy as np
import torch


class MLP(torch.nn.Module):
    def __init__(self, dim: int, width: int, classes: int, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.net = torch.nn.Sequential(torch.nn.Linear(dim, width), torch.nn.ReLU(), torch.nn.Linear(width, classes))
