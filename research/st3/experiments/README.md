# ST3: Development experiments, 15 December 2026

The official primary metric is mean within-painting Pearson correlation across
languages (higher is better). Vote log loss in bits is secondary (lower is
better). These are local Development results, not official Evaluation scores.

| Completed comparison | Train-only CV contrast | Development contrast | Development vote log loss |
| --- | ---: | ---: | ---: |
| Archived SigLIP image-logistic reference | — | 0.46383 | 0.75133 |
| Low-count Train votes + four vision banks | 0.44138 → 0.45399 | **0.47477** | 0.76340 |
| Visual nearest-neighbor residuals | 0.44118 → 0.44504 | 0.45763 | 0.75889 |
| Contrast-aware vs vote-loss fits (selected vote-loss fusion) | 0.44093 → 0.44823 | 0.46115 | 0.76593 |

For the low-count candidate, four disjoint Train painting folds improved.
Development covers 849 image-language pairs, 85 paintings total, 82 eligible
for the primary metric. The paired painting-bootstrap 95% interval on the
primary improvement is [−0.01280, +0.03556], so the improvement remains uncertain.
See [full aggregate scores](development_metrics.json).

## What ran

- `extra_train_votes.py`: compares weighted inclusion of official Train groups
  below five votes and frozen vision fusion. Inference uses only an image and
  the target language. The selected candidate makes a 0.75 correction relative to
  a local SigLIP-only control, anchored to the archived SigLIP logistic baseline.
  The cache used by the control is distinct from the archived baseline's model.
  Two Development keys have missing visual caches. Their baseline predictions
  are retained; their paintings are ineligible for the primary score.
- `direct_contrast.py`: compares differentiable within-painting Pearson and
  vote objectives. Direct contrast overfit the folds; regularized vote loss won
  selection but did not beat the Development incumbent.
- `retrieval_contrast.py`: nearest-painting language residuals. It expects the
  local `oof_intermediate.npz` produced by `contrast_ensemble.py` and uses its
  first (SigLIP-only) control.
- `contrast_ensemble.py`: standalone encoder/regularization grid. The original
  broad sweep was stopped after several Train fit configurations; there is no
  final Development score from that sweep.
- `calibrate_votes.py`: experimental positive-affine probability calibration
  that preserves within-painting Pearson. The original run was stopped; there
  is no reported result. It needs the locally generated low-count report and
  archive and refits only the selected model and its control.

## Reproduce locally

From the branch root, install `numpy`, `pandas`, and `scipy` (the verified
local replay used NumPy 2.3.5, pandas 2.2.3 and SciPy 1.17.0). Keep official
Train annotations and Development inputs at their canonical locations
`annotations/artelingo28_train_val.csv` and `phase_inputs/dev/st3_test.csv`.
Supply the local painting-keyed cache files, with `paintings` and `features`
arrays, and the archived incumbent `visual_logistic.csv`. Names, shapes and
SHA256 fingerprints are in [input_checksums.json](input_checksums.json).
No cache, dataset, baseline CSV, scored rows, prediction ZIP, or model weights
are included in this update. Original caches are required for exact replay;
the older cached SigLIP control export could not be regenerated from a pinned
extractor in this branch. The existing baseline runner
`python -m research.st3.run --help` documents reproducing the development
baseline separately.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research.st3.experiments.extra_train_votes \
  --repo-root . --features /path/to/local-cache \
  --anchor /path/to/visual_logistic.csv --out /path/to/local-results
python -m research.st3.experiments.validate_development \
  --repo-root . --archive /path/to/local-results/ST3_Development_Votes_Train.zip
```

Other experiment entry points accept the same options. For retrieval use the
same `--out` as the grid. For calibration use the same `--out` as low-count training.
Development labels are used for final scoring, not for fitting or selection.
Do not submit these Development archives as Evaluation submissions.

## December 16 follow-up

[Read the three comparisons against 0.47477, including the 0.47539 language-coupling candidate.](dec16/README.md)
