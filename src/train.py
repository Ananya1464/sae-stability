"""Training loop for TopK SAEs. Works identically on toy activations here
and on harvested LLM activations on Colab."""

import torch

from .sae import TopKSAE


def train_sae(x: torch.Tensor, d_sae: int, k: int, seed: int,
              epochs: int = 30, batch_size: int = 512, lr: float = 1e-3,
              verbose: bool = True) -> TopKSAE:
    torch.manual_seed(seed)
    d_model = x.shape[1]
    sae = TopKSAE(d_model, d_sae, k, seed=seed)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n = x.shape[0]

    for epoch in range(epochs):
        perm = torch.randperm(n)
        total, batches = 0.0, 0
        for i in range(0, n, batch_size):
            xb = x[perm[i : i + batch_size]]
            recon, _ = sae(xb)
            loss = ((recon - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae._normalize_decoder()
            total += loss.item()
            batches += 1
        if verbose:
            print(f"  seed={seed} epoch={epoch + 1} mse={total / batches:.6f}")
    return sae
