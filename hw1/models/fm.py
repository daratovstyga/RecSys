import torch
from torch import nn


class FactorizationMachine(nn.Module):
    def __init__(self, n_features, factors=16, init_std=0.05):
        super().__init__()
        self.pad = n_features
        self.bias = nn.Parameter(torch.zeros(()))
        self.linear = nn.Embedding(n_features + 1, 1, padding_idx=self.pad)
        self.latent = nn.Embedding(n_features + 1, factors, padding_idx=self.pad)
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.latent.weight, std=init_std)
        with torch.no_grad():
            self.latent.weight[self.pad].zero_()

    def forward(self, indices):
        linear = self.linear(indices).sum(dim=1).squeeze(-1)
        v = self.latent(indices)
        interactions = 0.5 * ((v.sum(dim=1) ** 2 - (v ** 2).sum(dim=1)).sum(dim=1))
        return self.bias + linear + interactions
