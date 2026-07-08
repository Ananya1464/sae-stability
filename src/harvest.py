"""Harvest residual-stream activations from Pythia on (free) Colab.

Run on Colab (T4 is plenty):
    !pip install transformer_lens datasets
    from src.harvest import harvest
    acts = harvest(n_tokens=2_000_000)   # ~1 GB fp16 for pythia-160m L8

Design notes for the compute-poor:
  * pythia-160m, layer 8 residual stream (d_model=768) — the exact setup
    used by SAEBench and the feature-consistency papers, so results are
    directly comparable to published numbers.
  * Harvest ONCE, save to Drive, train all SAE seeds from the same file.
    Seeds must differ only in SAE init/shuffling, never in data.
"""

import torch


def harvest(model_name: str = "EleutherAI/pythia-160m",
            layer: int = 8,
            n_tokens: int = 2_000_000,
            ctx_len: int = 128,
            batch_size: int = 16,
            dataset: str = "monology/pile-uncopyrighted",
            out_path: str = "activations_pythia160m_L8.pt") -> torch.Tensor:
    from datasets import load_dataset
    from transformer_lens import HookedTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HookedTransformer.from_pretrained(model_name, device=device)
    hook = f"blocks.{layer}.hook_resid_post"

    ds = load_dataset(dataset, split="train", streaming=True)
    it = iter(ds)

    chunks, total = [], 0
    while total < n_tokens:
        texts = [next(it)["text"] for _ in range(batch_size)]
        toks = model.to_tokens(texts)[:, :ctx_len]
        with torch.no_grad():
            _, cache = model.run_with_cache(
                toks, names_filter=hook, return_type=None)
        acts = cache[hook].reshape(-1, model.cfg.d_model)
        chunks.append(acts.half().cpu())
        total += acts.shape[0]
        if total % 100_000 < acts.shape[0]:
            print(f"  {total:,}/{n_tokens:,} tokens")

    all_acts = torch.cat(chunks)[:n_tokens]
    torch.save(all_acts, out_path)
    print(f"Saved {all_acts.shape} -> {out_path}")
    return all_acts
