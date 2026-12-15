# ST2 Development experiment log | 15 December 2026

All scores are local Development log loss (bits per vote, lower is better), scored on the same 2,320 official triples across 83 paintings and 21 target languages. These results do not report a Codabench submission or rank. The working target is 0.6800.

| Method | Development loss | Decision |
| --- | ---: | --- |
| Rank-8 DINOv2 adapter, reference | 0.69265198 | Starting reference |
| Cross-fitted visual prior and noisy covariance, blended | 0.69716288 | Do not promote |
| Noisy covariance, offset only | 0.69290704 | Do not promote |
| Logistic-normal binomial update | 0.69378444 | Do not promote |
| Calibration by number and agreement of revealed sources | 0.69215293 | Working reference; improved all three Train folds, small Development gain |
| Image × vote-panel kernel, blended | 0.69288451 | Do not promote |
| Style-robust version, blended | 0.69291099 | Do not promote |
| Style-robust offset | 0.69213674 | Negligible Development change; weaker on two Train folds |
| Image + title offset | 0.69197587 | Development-only gain; weaker on all three Train folds |
| Title-only offset | 0.69174987 | Experimental; weaker on all three Train folds |

The source-agreement calibration reduced average Train fold loss from 0.64728914 to 0.64652165. The paired 95% painting-bootstrap interval for its Development loss change was [−0.001807, +0.000673]. The title-only offset reduced Development loss by 0.000403 relative to the calibrated reference, but raised average Train fold loss to 0.646614. Keep the calibrated model as the working reference.

Folds were disjoint by painting and variants were selected on Train before Development scoring. At prediction time the variants used official phase inputs only: the image, officially revealed vote fractions, language names and, for the title experiment, a title derived from the official painting identifier with artist and year removed. No prediction archives, model weights or annotation files are stored in this experiment log.

Source, commands and aggregate fold metrics: [reproduction guide](reproduce/README.md).

## Separate Development-tuned exploration

A [nonlinear calibration selected using Development labels](development-tuned-center-shrink/README.md) gives **0.67997321** on that same Development set. The frozen correction is worse on all three Train out-of-fold painting splits. It is recorded for reproducibility only, not a held-out improvement or an Evaluation candidate. The Train-selected working reference remains 0.69215293.

See the [complete ST2 research archive and sibling tracks](ARCHIVE.md).
