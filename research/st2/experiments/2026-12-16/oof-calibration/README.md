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
