# ST2 title offset: 0.691749865 on Development

This is the `title_delta|0.25` variant (0.6917 to four decimal places). It starts from the DINOv2 rank-8 model with source-agreement calibration. The correction adds 0.25 times the difference between title-conditioned and no-title logits to the calibrated reference logit. The title encoder uses the title parsed from the public artwork identifier, not annotator captions.

- [Rank-8 DINOv2 model](../archived-sources/st2_dino_rank8.py)
- [Source-agreement calibration](../reproduce/panel_temperature.py) and [inference-only calibration](../reproduce/apply_temperature.py)
- [Title encoder](../reproduce/encode_titles.py) and [training and scoring script](../reproduce/title_prior.py)
- [Dependencies, feature caches and exact reproduction commands](../reproduce/README.md)
- [Original aggregate comparison](../reproduce/title_metrics.json)

## Train out-of-fold predictions

[Fold 0](fold-0.csv.gz) · [Fold 1](fold-1.csv.gz) · [Fold 2](fold-2.csv.gz) · [Counts, checksums and scores](manifest.json)

Each file contains `painting, source_language, target_language, mask, fold, p_positive`. A painting appears only in its held-out fold. Four simulated reveal masks per painting (seed 815) generate 176,920 painting–source–target–mask rows over 1,553 scored Train paintings. These are predictions, not ground-truth votes or Development/Evaluation submissions. The same predicted target may appear for multiple revealed source languages because the model uses the whole revealed panel.

Mean Train-fold log loss was **0.646614** for this variant versus **0.646522** for the calibrated reference. On Development the title variant scored **0.691749865** versus **0.692152926** for the reference. It was worse on all three Train folds, so keep the two results separate and do not interpret 0.6917 as the CV result.

To verify the files and replay the fold scores, run from the research checkout, with the official annotations and archived split table available:

```sh
PYTHONPATH=. python research/st2/experiments/2026-12-15/title-offset-06917/verify_oof.py \
  --repo . --expect research/st2/experiments/2026-12-15/reproduce/title_metrics.json
```
