# ST2 · Calibration of multilingual sentiment predictions

The starting point is the [title-offset model and its three Train folds](../../2026-12-15/title-offset-06917/README.md). [Training and feature extraction](../../2026-12-15/reproduce/README.md) describe the upstream DINOv2 pipeline. This directory includes the original Development predictions in base69175.zip. The replay starts from those predictions and the released Train OOF files. It does not retrain DINOv2.

| Experiment | Train mean across three folds | Development log loss |
|---|---:|---:|
| Title offset | 0.646614 | 0.691750 |
| [Central shrinkage](dot_run/cv.csv) | 0.646071 | [0.688480](dot_run/ST2_Dot_OOF.zip) |
| [Exponential shrinkage](refine_run/cv.csv) | 0.646046 | [0.688452](refine_run/ST2_Refined.zip) |

Each fold holds out entire paintings. Four simulated masks produce 176,920 triples across 1,553 Train paintings. Repeated source rows keep their hierarchical scoring weights. Development covers 2,320 triples, 83 paintings and 21 target languages.

The first search compared 94 corrections with the identity. The second compared 225 settings including the first winner. Each search minimized mean fold loss subject to no increase in any fold versus its starting point. For a logit z, the first correction is z × (1 − 0.2 exp(−z²)). The second replaces it with z × (1 − 0.5 exp(−2|z|)). Both act directly on the original predictions.

The second change improved 12 languages. Its paired difference was −0.000028 with an approximate 95% interval of [−0.000453, 0.000387] from 20,000 painting resamples holding the original hierarchical weights fixed. This is too small to establish a reliable improvement. Both scores round to 0.6885.

## Interpretation

The initial title offset regressed on all three Train folds. Earlier [Development exploration](../../2026-12-15/development-tuned-center-shrink/README.md) informed the choice of calibration family. The two grids here use Train only for parameter selection. The same folds were reused, and the fitted alternatives use cross-fitted predictions without nested base-model retraining. Treat these as exploratory selection scores and local Development diagnostics. Final Evaluation remains unseen.

## Reproduction

From the repository root, use Python 3.12 and Bash on Linux. The script writes to a fresh temporary directory and prints its path.

```bash
exp=research/st2/experiments/2026-12-16/oof-calibration
python -m pip install -r "$exp/requirements.txt"
bash "$exp/replay.sh"
```

Use `bash "$exp/replay.sh" full` to also train the [five-fold CPU models](../../2026-12-15/work-reproduction/README.md), run the two-branch OpenCLIP network (0.712323), add semantic features (0.715530), and replay the earlier proxy-based agreement transfer (0.691547). These auxiliary runs use different masks and fold definitions. Each results directory contains the search table, selected parameters and language diagnostics. The full command regenerates intermediate arrays. The [Colab notebook](ST2_Colab.ipynb) is an optional GPU extension for DINOv2 and SigLIP2. It has not been run on GPU here.

## Conditional calibration

[Adaptive predictions](adaptive_run/ST2_Adaptive.zip) reached 0.687739 on Development, compared with 0.688452 for exponential shrinkage. See the [396 adjustments and identity](adaptive_run/grid.csv), [locked rule](adaptive_run/locked.json), and [per-language scores](adaptive_run/languages.csv).

The search crosses 11 conditioning signals with six logit corrections and six coefficients. We select the lowest mean Train loss among rules improving every fold and at least three of the four mask indices. The selected rule improves all four. It adjusts the exponential shrinkage logit by 0.2 × tanh(5μ − m) × (b − 0.8). Here μ is the average revealed share minus the corresponding language prior, m is the mean raw logit deviation from language priors over hidden targets, and b is the target prior logit. Priors use eligible votes outside the held-out fold, with 3.5 positive pseudo-votes out of five. Development uses priors estimated on Train.

Mean Train loss decreased from 0.646046 to 0.645609. On Development 14 of 21 languages improved. The paired change was −0.000713 with an approximate 95% interval of [−0.001498, 0.000043]. The interval includes zero. Masks share paintings and the three folds have already supported earlier searches. These results remain exploratory.

## Language effects and stability

The [language search](lang_run/grid.csv) combines six statistics of each target language with ten features of the source panel or the predicted logits and eight coefficients. Each statistic uses only training paintings outside the current fold. The selection rule is unchanged from conditional calibration. The selected term measures how far a language usually deviates from the other languages on the same painting, interacting with the fraction of source panels reporting unanimous sentiment and the initial prediction relative to its language prior.

All three Train folds and all four mask indices improved. Mean loss fell from 0.645609 to 0.645316. Development loss increased from 0.687739 to 0.687964 on the same 2,320 triples. Seven languages improved. The paired difference interval includes zero. Keep the conditional calibration for now.

The [stability diagnostic](lang_run/stability.csv) selects on two folds and tests the rule on the remaining fold. The diagnostic omits pooled mask constraints because they would expose the held-out fold. Each split selected a different rule and two of the three held-out changes were unfavorable. The diagnostic reuses the existing base OOF predictions and does not refit the full upstream pipeline.

A second [smooth calibration experiment](smooth_run/locked.json) averages 15 regularized logit adjustments fitted on two folds at a time. All three held-out folds regressed. No Development predictions were generated for that experiment. Run replay.sh to repeat both experiments.
