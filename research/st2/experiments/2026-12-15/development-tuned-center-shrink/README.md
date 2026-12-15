# ST2 central shrinkage: exploratory Development fit

The official-formula local Development log loss is **0.6799732059914004** on
2,320 triples across 83 paintings. The input is the separately tested
title-correction reference ZIP (score 0.6917498652878444). Neither reference
nor output predictions are distributed here.

**This is not a held-out improvement.** The nonlinear calibration parameters
were chosen by looking at those same Development labels. As a separate
post-hoc diagnostic, applying the now-fixed formula to the title reference's
out-of-fold Train predictions made all three painting folds worse. The
aggregates are in `center_shrink_metrics.json`; do not use these numbers to
choose another parameter set. This variant is exploratory and is not promoted
for Evaluation. A robust follow-up must choose the model and the calibration
on Train, then evaluate untouched paintings.

## Apply the fixed exploratory formula

Requires NumPy, pandas and SciPy, and the
`alimisara/artemotion-28` research checkout on `research/st2-multilingual`
for input-schema validation and submission serialization. The command does
not need labels, credentials or cached model weights; it takes a user-provided
reference ZIP and an official phase input. Exact score reproduction requires
the same title-correction reference ZIP and Development labels used for
scoring.

```sh
python apply_center_shrink.py \
  --official-repo /path/to/alimisara-artemotion-28 \
  --phase-input /path/to/alimisara-artemotion-28/phase_inputs/dev/st2_test.csv \
  --reference /path/to/title-correction-reference.zip \
  --output /path/to/development-experimental.zip
```

The program verifies the exact required keys, refuses to overwrite its
reference, writes `predictions.csv` inside the new ZIP, and validates it.
There is no upload or submission step.
