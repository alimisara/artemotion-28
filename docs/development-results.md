# Experimental results

The unit of validation is the painting. All responses to one painting belong to the same fold. Training-fold scores describe model selection. The tables below report separate measurements on Development.

## ST1 · Emotion classification

| Model | Text macro-F1 | Multimodal macro-F1 |
|:--|--:|--:|
| Earlier lexical system | 0.56075 | 0.56634 |
| Lexical reference rebuilt on the new folds | 0.55810 | 0.55871 |
| Extended multilingual classifier | **0.56730** | **0.56847** |

On the same folds, the extended model improved mean training macro-F1 from 0.54212 to 0.55254. On 8,057 genuine development captions the paired multimodal gain over the rebuilt reference was 0.00975, with a 95% painting-bootstrap interval of [0.00298, 0.02032]. The earlier system used a different split. Its gap of 0.00213 is descriptive.

The [image substitution analysis](../research/st1/full_fusion/dev_report.json) identified 7,946 unambiguous pairs. Only the genuine image yielded a correct prediction in 263 pairs, compared with 215 for the substituted image (one-sided McNemar p = 0.0157). The incremental gain over text alone was 0.00117, with an interval spanning zero.

## ST2 · Sentiment transfer

| Model | Development log loss ↓ |
|:--|--:|
| Rank-eight visual adapter | 0.69265 |
| Source agreement | 0.69215 |
| Title adjustment | 0.69175 |
| Exponential shrinkage | 0.68845 |
| Conditional calibration | **0.68774** |

The [calibration study](../research/st2/experiments/2026-12-16/oof-calibration/) covers 2,320 source–target triples across 83 paintings and 21 targets. The title adjustment worsened all three training folds despite its small development gain. The final step improved 14 languages over shrinkage alone. The paired loss change was −0.000713 with a 95% interval of [−0.001498, 0.000043]. Earlier inspection of development errors informed the family of corrections.

## ST3 · Image-only sentiment

| Model | Mean correlation ↑ |
|:--|--:|
| SigLIP logistic classifier | 0.46383 |
| Visual fusion and additional votes | 0.47477 |
| Cross-language residual covariance | 0.47539 |
| Language calibration | 0.48182 |
| Spatial correction | **0.48290** |

The [spatial comparison](../research/st3/experiments/dec16/ranking/) covered 849 painting–language pairs in 22 languages. Eighty-two paintings qualified for the primary metric. The 95% interval for language calibration was [0.00053, 0.01250]. The spatial correction added 0.00108 with an interval of [−0.00064, 0.00289].

The intervals condition on the fitted predictions. They exclude uncertainty from model selection and retraining.
