"""Minimal TopK Sparse Autoencoder (Gao et al. 2024 style).

TopK SAEs were chosen because SAEBench and the feature-consistency
literature find TopK/BatchTopK give the highest cross-seed consistency,
making them the right baseline for a stability study.
"""

import torch
import torch.nn as nn


class TopKSAE(nn.Module):
    def __init__(self, d_model: int, d_sae: int, k: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        w = torch.randn(d_model, d_sae, generator=g) / d_model**0.5
        self.W_enc = nn.Parameter(w.clone())
        self.W_dec = nn.Parameter(w.t().clone())  # (d_sae, d_model)
        self._normalize_decoder()

    @torch.no_grad()
    def _normalize_decoder(self):
        self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True) + 1e-8

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        topk = torch.topk(pre, self.k, dim=-1)
        acts = torch.zeros_like(pre)
        acts.scatter_(-1, topk.indices, torch.relu(topk.values))
        return acts

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return acts @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor):
        acts = self.encode(x)
        recon = self.decode(acts)
        return recon, acts

    @property
    def decoder_directions(self) -> torch.Tensor:
        """Unit-norm feature directions, shape (d_sae, d_model)."""
        w = self.W_dec.detach()
        return w / (w.norm(dim=1, keepdim=True) + 1e-8)
