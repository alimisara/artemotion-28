# ST2 · Cross-language sentiment transfer

For a given painting, the model estimates the positive vote share of a target group using the image and the responses revealed for other languages. All source rows for the same target receive the same prediction. The scoring function retains the weight of each ordered language pair.

| Stage | Evidence and method | Development log loss ↓ |
|:--|:--|--:|
| [Visual model](experiments/2026-12-15/reproduce/) | DINOv2 with a rank-eight adapter and masked votes | 0.69265 |
| Source agreement | Number and agreement of observed language groups | 0.69215 |
| [Title adjustment](experiments/2026-12-15/title-offset-06917/) | Multilingual E5-small encoding of the artwork title | 0.69175 |
| Exponential shrinkage | Reduced confidence near the decision boundary | 0.68845 |
| [Conditional calibration](experiments/2026-12-16/oof-calibration/) | Observed deviations from language priors | **0.68774** |

The [experiment index](experiments/2026-12-15/ARCHIVE.md) records alternative models. The [panel covariance study](experiments/2026-12-16/panel-conditioning/) found no consistent improvement across training folds. An earlier [development-fitted diagnostic](experiments/2026-12-15/development-tuned-center-shrink/) used the scoring labels and is excluded from the comparison.
