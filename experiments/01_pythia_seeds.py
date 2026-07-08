"""Experiment 01 — Cross-seed SAE stability on Pythia-160M (Colab).

Phase A (this script): train 3 TopK SAEs (d_sae=16384, k=32) with different
seeds on the SAME harvested activations; compute PW-MCC via Hungarian
matching. Expected: high consistency for high-frequency features, long tail
of unstable rare features (mirrors Experiment 00 and published Pythia-160M
consistency numbers).

Phase B (next milestone): label concept-relevant features via sparse
probing on labeled datasets (toxicity: civil_comments; sentiment: sst2;
PII-like patterns) and test whether concept-relevant features sit in the
stable or fragile part of the distribution.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.matching import hungarian_match
from src.train import train_sae

ACTS_PATH = "activations_pythia160m_L8.pt"


def main():
    x = torch.load(ACTS_PATH).float()
    print(f"Loaded activations: {x.shape}")

    seeds = [0, 1, 2]
    saes = {s: train_sae(x, d_sae=16_384, k=32, seed=s, epochs=1,
                         batch_size=4096, lr=3e-4) for s in seeds}

    for a, b in [(0, 1), (0, 2), (1, 2)]:
        _, _, matched = hungarian_match(
            saes[a].decoder_directions, saes[b].decoder_directions)
        print(f"Seeds ({a},{b}): PW-MCC = {matched.mean():.3f} | "
              f"fraction fragile (<0.7) = {(matched < 0.7).float().mean():.1%}")

    for s, sae in saes.items():
        torch.save(sae.state_dict(), f"sae_pythia160m_L8_seed{s}.pt")


if __name__ == "__main__":
    main()
