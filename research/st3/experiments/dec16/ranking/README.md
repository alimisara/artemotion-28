# ST3: ranking follow-up

These experiments compare to the exact Development archive from the [cross-language
coupling run](../README.md). They use four painting-disjoint groups in the official
Train split. Within each experimental family, development labels are used only for
scoring the Train-selected correction. No title, caption, source-language observation,
or Evaluation label is an inference input. Higher contrast is better; lower
vote log loss is better.

| Method | Train CV contrast | Official Development contrast | Dev vote log loss (bits) |
| --- | ---: | ---: | ---: |
| Language-coupling incumbent | 0.454896 | 0.475392 | 0.763958 |
| Nested-cultural calibration | **0.457976** | **0.481822** | 0.763511 |
| DINO region features | 0.455067 | 0.476738 | **0.763317** |
| Paired-vote ranking | 0.455915 | 0.475556 | 0.764206 |
| Nonlinear image kernels / residual boosting, selected kernel | 0.456272 | 0.473338 | 0.764045 |

The selected cultural calibrator estimates a handful of nonlinear correction
terms per language from image-model probabilities. Each outer fold's training
inputs to the calibrator come from two nested painting-disjoint fits; the outer
holdout votes never appear in them. The final fit uses only official Train
out-of-fold predictions. All four outer Train folds improved. The candidate
gains +0.006429 in Development; the nominal paired 95% painting-bootstrap
interval is [+0.000525, +0.012500]. This interval is per comparison, not
adjusted for multiple experimental families. The candidate remains a
Development result, not a verified official Evaluation rank.

The spatial candidate adds visual contrasts from DINO's 3×3 region grid. It
learns the region basis and scaling on the fit paintings, before applying to
the held-out images. Train selected the region-only correction at weight 0.2.
It improved 3 of 4 held-out Train folds. Paired 95% painting-bootstrap interval
for the Development gain is [-0.000431, +0.003216], so this is not proof that the
candidate ranks higher out of sample. Exactly 849 Development keys and 82
primary-metric paintings were verified; the two missing visual-bank keys reuse
incumbent predictions. The official Evaluation inputs are separate.

## Reproduce

First recreate the local `ST3_Development_Couplage_Langues.zip` and obtain the
frozen visual banks using the [previous instructions](../README.md).
The spatial arm additionally needs `dinov2_st2_spatial_features.npz`
(`paintings` and `patch_mean` arrays, 9 regions per painting; SHA256 `ff9adc8fe1f3c4ab66c78adab85fffa07238a97d98c694d8e245159eecfcc5d1`). The ranking arms
use NumPy, SciPy, pandas, and scikit-learn.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research.st3.experiments.dec16.ranking.calibration \
  --repo-root . --features /path/to/local-caches \
  --incumbent-zip /path/to/ST3_Development_Couplage_Langues.zip \
  --out /path/to/local-ranking-results
python -m research.st3.experiments.validate_development \
  --repo-root . --archive /path/to/local-ranking-results/ST3_Development_Calibration_Culturelle.zip
```

The `nonlinear`, `pairwise`, and `spatial` modules use these same argument
names. This folder contains only source code and aggregated metrics; keep
input banks and local generated archives out of version control.

## Follow-up against 0.48182: latent profiles

Nested low-rank forecast profiles and reliability gates were tested on the calibrated incumbent. The Train-selected latent correction improved 3 of 4 painting-disjoint folds (0.457976 → 0.458334), but exact Development contrast fell from 0.481822 to 0.481271 (paired 95% improvement interval -0.002844 to +0.001653). Vote log loss rose from 0.763511 to 0.763589. It was not adopted.

To reproduce, run `python -m research.st3.experiments.dec16.ranking.latent_calibration` with the same common flags as above, but point `--incumbent-zip` to the locally reproduced `ST3_Development_Calibration_Culturelle.zip`.

## Matched spatial blend against 0.48182

The region residual was compared against the exact nested cultural-calibration reference, not the earlier coupling model. A blend of 0.20 was selected inside four painting-disjoint Train folds (0.457976 → 0.458141, three folds improve). Development contrast increases to **0.482905** from 0.481822, and vote loss improves to 0.762902 from 0.763511. The paired 95% painting-bootstrap interval for the gain is [-0.000644, +0.002894], so this modest improvement is inconclusive; Development is not Evaluation. This is an exploratory combination of two previously evaluated components. The official local validator verified all 849 Development keys.

Run `python -m research.st3.experiments.dec16.ranking.matched_spatial` with the common flags and with the local `ST3_Development_Calibration_Culturelle.zip` as `--incumbent-zip`. It also requires `dinov2_st2_spatial_features.npz` with the checksum listed above. Predictions stay local.
