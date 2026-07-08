"""Synthetic superposition data (Elhage et al. 2022, 'Toy Models of
Superposition').

We embed n_true sparse ground-truth features into a lower-dimensional
activation space. Crucially, some features are RARE — a stand-in for
safety-relevant concepts (refusal triggers, deception cues, toxic intent),
which fire on a small fraction of tokens in real corpora. This lets us ask
the project's core question in a setting with known ground truth:

    Are rare features recovered less stably across SAE training seeds?
"""

from dataclasses import dataclass

import torch


@dataclass
class ToyConfig:
    d_model: int = 32          # activation dimension (superposed)
    n_true: int = 64           # number of ground-truth features
    n_rare: int = 8            # first n_rare features are rare
    p_rare: float = 0.004      # firing probability of rare features
    p_common: float = 0.05     # firing probability of common features
    noise: float = 0.01
    seed: int = 1234


def make_ground_truth(cfg: ToyConfig) -> torch.Tensor:
    g = torch.Generator().manual_seed(cfg.seed)
    dirs = torch.randn(cfg.n_true, cfg.d_model, generator=g)
    return dirs / dirs.norm(dim=1, keepdim=True)


def sample_activations(cfg: ToyConfig, n_samples: int, dirs: torch.Tensor,
                       seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    probs = torch.full((cfg.n_true,), cfg.p_common)
    probs[: cfg.n_rare] = cfg.p_rare
    fire = torch.rand(n_samples, cfg.n_true, generator=g) < probs
    mags = torch.rand(n_samples, cfg.n_true, generator=g) + 0.5  # U[0.5, 1.5]
    coeffs = fire.float() * mags
    x = coeffs @ dirs
    x += cfg.noise * torch.randn(n_samples, cfg.d_model, generator=g)
    return x
