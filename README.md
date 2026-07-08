# fragile-features — How stable are safety-relevant SAE features?

Sparse autoencoders (SAEs) are the workhorse of mechanistic interpretability,
and safety applications increasingly depend on individual SAE features
(refusal steering, misalignment debugging, toxicity monitoring). But
2025–26 work showed SAE feature dictionaries vary across training seeds,
with rare features being least consistent. Safety-relevant concepts are
usually *rare* in pretraining data.

**Hypothesis: the features safety applications rely on are disproportionately
the unstable ones.** If true, single-SAE safety monitoring is fragile in a
quantifiable way — and this repo aims to quantify it.

## Status: Day 1 — toy validation complete ✅

Experiment 00 tests the pipeline where ground truth is known: synthetic
superposition data (Elhage et al. 2022 setup) with 8 rare features
(p=0.004, the safety proxy) and 56 common ones (p=0.05), 3 TopK SAEs
trained from different seeds, features matched across seeds with
Hungarian/PW-MCC.

| Metric (mean |cosine|)        | Rare features | Common features |
|-------------------------------|--------------:|----------------:|
| Ground-truth recovery         | 0.800         | 0.999           |
| Cross-seed stability          | 0.834 ± 0.226 | 1.000 ± 0.000   |
| Fraction fragile (< 0.7)      | **33.3%**     | 0.0%            |

Common features are recovered and reproduced essentially perfectly; a third
of rare features are fragile. The hypothesized effect exists cleanly in the
controlled setting.

## Run it

```bash
pip install -r requirements.txt
python experiments/00_toy_validation.py   # CPU, ~2 minutes
```

## Roadmap

- [x] **Exp 00** — toy validation with known ground truth (CPU)
- [ ] **Exp 01** — cross-seed PW-MCC on Pythia-160M L8, 3 seeds,
      d_sae=16k, 2M tokens (free Colab; `src/harvest.py` + `experiments/01_pythia_seeds.py`)
- [ ] **Exp 02** — label concept-relevant features by sparse probing
      (toxicity via civil_comments, sentiment via sst2, PII-like patterns);
      test whether they concentrate in the fragile tail
- [ ] **Exp 03** — subspace stability: even if individual features are
      unstable, is the concept *subspace* reproducible? (motivated by
      arXiv 2606.12138)
- [ ] **Exp 04** — practical mitigation: does ensembling k seeds recover a
      stable safety-feature dictionary, and at what compute cost?

## Repo layout

```
src/sae.py        TopK SAE (Gao et al. 2024 style)
src/toy_data.py   synthetic superposition generator (rare/common features)
src/matching.py   Hungarian matching, PW-MCC, ground-truth recovery
src/train.py      training loop (shared by toy and Pythia experiments)
src/harvest.py    Pythia-160M activation harvesting (Colab)
experiments/      numbered, reproducible experiments
research_log/     daily log: what I did, learned, and will do next
```

## What's not done yet (honest)

- No real-model results yet — everything above is the toy setting.
- The fragility threshold (0.7) is arbitrary; needs a random-matching
  baseline for calibration.
- "Rare" is a proxy for "safety-relevant"; Exp 02 tests the actual claim.
- Toy SAEs are small (d_sae=128); toy conclusions may not transfer, which
  is exactly why Exp 01–02 exist.
