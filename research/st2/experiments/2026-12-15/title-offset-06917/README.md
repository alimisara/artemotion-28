# ST2 title offset: 0.691749865 on Development

This is the `title_delta|0.25` variant (0.6917 to four decimal places). It starts from the DINOv2 rank-8 model with source-agreement calibration. The correction adds 0.25 times the difference between title-conditioned and no-title logits to the calibrated reference logit. The title encoder uses the title parsed from the public artwork identifier, not annotator captions.

- [Rank-8 DINOv2 model](../archived-sources/st2_dino_rank8.py)
- [Source-agreement calibration](../reproduce/panel_temperature.py) and [inference-only calibration](../reproduce/apply_temperature.py)
- [Title encoder](../reproduce/encode_titles.py) and [training and scoring script](../reproduce/title_prior.py)
- [Visual model and calibration](../reproduce/README.md)
- [Original aggregate comparison](../reproduce/title_metrics.json)



## Training predictions

Three painting-disjoint folds and four masks per painting produced 176,920 source–target observations. These predictions supplied the starting logits for [conditional calibration](../../2026-12-16/oof-calibration/).
