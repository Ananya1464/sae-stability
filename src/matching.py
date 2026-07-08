"""Feature matching and stability metrics.

Implements the two measurements the whole project rests on:
  1. Ground-truth recovery — how well does an SAE dictionary recover known
     feature directions (toy setting only).
  2. Cross-seed correspondence — Hungarian (optimal bipartite) matching
     between two SAE dictionaries on cosine similarity; the mean matched
     cosine is the pairwise Max-Cosine-Correspondence (PW-MCC) used in the
     2025-26 feature-consistency literature.
"""

import torch
from scipy.optimize import linear_sum_assignment


def cosine_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a / (a.norm(dim=1, keepdim=True) + 1e-8)
    b = b / (b.norm(dim=1, keepdim=True) + 1e-8)
    return a @ b.t()


def hungarian_match(dict_a: torch.Tensor, dict_b: torch.Tensor):
    """Optimal 1:1 matching between feature dictionaries.

    Uses |cosine| since a feature direction and its negation encode the
    same axis. Returns (row_idx, col_idx, matched_cosines).
    """
    sim = cosine_matrix(dict_a, dict_b).abs()
    row, col = linear_sum_assignment(-sim.numpy())
    matched = sim[row, col]
    return row, col, matched


def ground_truth_recovery(sae_dirs: torch.Tensor, true_dirs: torch.Tensor):
    """For each ground-truth direction, the best |cosine| in the SAE dict,
    and which SAE feature achieved it."""
    sim = cosine_matrix(true_dirs, sae_dirs).abs()
    best, idx = sim.max(dim=1)
    return best, idx


def stability_report(sae_a, sae_b, true_dirs: torch.Tensor, n_rare: int):
    """Compare cross-seed stability of features aligned to rare vs common
    ground-truth directions."""
    da, db = sae_a.decoder_directions, sae_b.decoder_directions

    rec_a, idx_a = ground_truth_recovery(da, true_dirs)
    rec_b, _ = ground_truth_recovery(db, true_dirs)

    _, _, matched = hungarian_match(da, db)

    # For each true feature, how stable is the SAE feature representing it
    # in seed A when matched into seed B's dictionary?
    sim_ab = cosine_matrix(da, db).abs()
    per_true_stability = sim_ab[idx_a].max(dim=1).values

    return {
        "recovery_rare_a": rec_a[:n_rare],
        "recovery_common_a": rec_a[n_rare:],
        "recovery_rare_b": rec_b[:n_rare],
        "recovery_common_b": rec_b[n_rare:],
        "pw_mcc": matched.mean().item(),
        "stability_rare": per_true_stability[:n_rare],
        "stability_common": per_true_stability[n_rare:],
    }
