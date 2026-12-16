# ST3 Development: December 16 follow-up

These runs compare with the [December 15 low-count model](../README.md), not the
older image-logistic baseline. Candidates, weights, and hyperparameters were
selected using four disjoint official Train painting folds. Development labels
were used only for final scoring. Inputs at inference are the requested
language and image-derived features; no captions, titles, source-language
predictions, or Evaluation labels enter the model.

| Candidate | Train CV contrast | Development contrast | Development vote log loss (bits) |
|---|---:|---:|---:|
| December 15 incumbent | 0.453992 | 0.474772 | 0.763396 |
| Cross-language residual covariance | **0.454901** | **0.475392** | 0.763958 |
| Visual concept and palette interactions | 0.455040 | 0.470494 | 0.766642 |
| Eight-emotion supervision | 0.454835 | 0.470691 | 0.772227 |

Language covariance treatment shares visual interaction coefficients between
languages that have similar Train residuals after removing each painting’s
common residual. The selected fit learned covariance separately inside each
fold and improved all four folds. The Development gain of +0.000621 remains
inconclusive (95% paired painting-bootstrap interval -0.001834 to +0.003112).
The negative visual-attribute and eight-emotion comparisons are retained for
documentation, not as candidate submissions. See the full [aggregates](aggregate_metrics.json).
All scoring covers 849 rows and 82 eligible paintings. The Development score is
not an Evaluation score or leaderboard rank. Evaluation excludes English,
Arabic and Chinese and the protocol forbids Evaluation-painting annotations.

## Reproduction

Run from the repository root. First replay the [December 15 method](../README.md)
to create the local `ST3_Development_Votes_Train.zip` anchor, and use the same
frozen feature banks in `--features`; fingerprints are listed [here](../input_checksums.json).
The visual-attribute arm additionally needs the local `clip_semantic_st2_features.npz`
and `st2_palette_features.npz`. The eight-emotion arm additionally needs scikit-learn.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research.st3.experiments.dec16.language_coupling \
  --repo-root . --features /path/to/local-caches \
  --incumbent-zip /path/to/ST3_Development_Votes_Train.zip \
  --out /path/to/local-dec16-results
python -m research.st3.experiments.validate_development \
  --repo-root . --archive /path/to/local-dec16-results/ST3_Development_Couplage_Langues.zip
```

Other scripts accept the same arguments. This folder contains code and aggregate
results only. Intermediate and per-row files are not part of this commit.

## Ranking follow-up

See [nested calibration and other comparisons against 0.47539](ranking/README.md). The selected calibration scores 0.48182 on Development.
