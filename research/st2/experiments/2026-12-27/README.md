# ST2: conditional likelihood for visual language contrasts

The hypothesis is that differences in sentiment odds between languages are easier to estimate than the absolute sentiment of a painting. For a painting with two languages i and j, suppose their logits share an unknown painting intercept and have language-specific offsets. Conditional on a discordant pair of independent binary draws, the probability that i is positive and j negative is logistic(offset_i - offset_j). The shared intercept cancels. This is a composite likelihood with expected pair outcomes from the observed Train vote proportions, equal total possible pair weight per painting, and ridge regularization (0.001 for language intercepts, 0.015 for slopes). Repeated pairs are not treated as independent for uncertainty claims.

The matched language-only control learns offsets without images. The multimodal version uses 12 whitened fold-fitted OpenCLIP PCA components and 27 standardized concept similarities. The optimizer's analytic gradient is checked against a finite-difference directional derivative in each fit. At prediction time it estimates the shared painting intercept from revealed votes alone, assigning each source its fitting-language median count and adding two pooled-prior pseudo-votes. Target probabilities then follow from that intercept and the learned contrasts.

| Fold | Language blend delta | Visual blend delta | Visual-only logit offset delta |
|---|---:|---:|---:|
| 0 | -0.001031 | -0.001614 | -0.000069 |
| 1 | -0.001906 | -0.003143 | -0.000754 |
| 2 | +0.001221 | +0.000915 | +0.000116 |

All six contrast fits converged. The visual probability blend (fixed weight 0.20) beats its language-only control in all three folds, but worsens the incumbent in fold 2. A follow-up Train-only ablation isolates the incremental visual logit contrast relative to the language control at the same coefficient 0.20; it also worsens fold 2. Both fail the all-fold improvement gate. No Development labels are consulted and no candidate is promoted. The mean incumbent Train loss is 0.645609 and the local Development reference remains 0.687739.

The three outer folds hold out whole paintings and use four archived reveal masks, totaling 1,553 paintings. Incumbent predictions are the archived OOF anchor, not a fully nested upstream refit; the second variant was motivated by the first Train comparison, not independently selected. All weights follow the archived macro target/source scorer.

## Reproduction

Follow the [incumbent replay](https://github.com/alimisara/artemotion-28/tree/main/research/st2/experiments/2026-12-16/oof-calibration) at public main commit f6ddd35e84c4988f82daca018b99f312e3b5575a. Use the public feature bank `../results/st2-visual-ablation/openclip_embeddings.npz` relative to the trial working directory (SHA-256 `4d42f87d2d466adf9494b9021235dfb11537004af81ec29076ffc5264bc02186`).

```sh
mkdir -p conditional_contrast
PYTHONPATH=..:../research/st2/experiments/2026-12-16/oof-calibration \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python /path/to/conditional_contrast.py cv
```

The script writes the aggregate report to `conditional_contrast/train.json`. The optional Development prediction entry point is guarded by the Train decision. No predictions or data are published here.
