"""Experiment 00 — Toy validation of the full pipeline.

Question: in a setting where ground truth is KNOWN, are rare features
(the proxy for safety-relevant concepts) recovered less reliably and less
stably across SAE seeds than common features?

Runs entirely on CPU in ~1 minute. The same train/match code is reused for
Pythia activations in experiment 01.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.matching import hungarian_match, stability_report
from src.toy_data import ToyConfig, make_ground_truth, sample_activations
from src.train import train_sae


def main():
    cfg = ToyConfig()
    dirs = make_ground_truth(cfg)
    x = sample_activations(cfg, n_samples=60_000, dirs=dirs, seed=7)
    print(f"Data: {x.shape[0]} samples, d_model={cfg.d_model}, "
          f"{cfg.n_true} true features ({cfg.n_rare} rare @ p={cfg.p_rare}, "
          f"{cfg.n_true - cfg.n_rare} common @ p={cfg.p_common})\n")

    seeds = [0, 1, 2]
    saes = {}
    for s in seeds:
        print(f"Training SAE seed {s}:")
        saes[s] = train_sae(x, d_sae=128, k=4, seed=s, epochs=30, verbose=False)
        print()

    # Pairwise cross-seed analysis
    pairs = [(0, 1), (0, 2), (1, 2)]
    rare_stab, common_stab = [], []
    rare_rec, common_rec = [], []
    for a, b in pairs:
        rep = stability_report(saes[a], saes[b], dirs, cfg.n_rare)
        rare_stab.append(rep["stability_rare"])
        common_stab.append(rep["stability_common"])
        rare_rec += [rep["recovery_rare_a"], rep["recovery_rare_b"]]
        common_rec += [rep["recovery_common_a"], rep["recovery_common_b"]]
        _, _, matched = hungarian_match(
            saes[a].decoder_directions, saes[b].decoder_directions)
        print(f"Seeds ({a},{b}): PW-MCC = {rep['pw_mcc']:.3f} | "
              f"stability rare = {rep['stability_rare'].mean():.3f}, "
              f"common = {rep['stability_common'].mean():.3f}")

    rr = torch.cat(rare_rec).mean().item()
    cr = torch.cat(common_rec).mean().item()
    rs = torch.cat(rare_stab)
    cs = torch.cat(common_stab)

    print("\n================ SUMMARY ================")
    print(f"Ground-truth recovery |cos|  rare:   {rr:.3f}")
    print(f"Ground-truth recovery |cos|  common: {cr:.3f}")
    print(f"Cross-seed stability  |cos|  rare:   {rs.mean():.3f} "
          f"(± {rs.std():.3f})")
    print(f"Cross-seed stability  |cos|  common: {cs.mean():.3f} "
          f"(± {cs.std():.3f})")
    frac_fragile_rare = (rs < 0.7).float().mean().item()
    frac_fragile_common = (cs < 0.7).float().mean().item()
    print(f"Fraction 'fragile' (stability < 0.7)  rare:   "
          f"{frac_fragile_rare:.1%}")
    print(f"Fraction 'fragile' (stability < 0.7)  common: "
          f"{frac_fragile_common:.1%}")


if __name__ == "__main__":
    main()
