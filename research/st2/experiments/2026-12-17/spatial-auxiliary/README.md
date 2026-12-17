# Spatial eight-emotion auxiliary model

This auxiliary head used the eight original emotion counts to estimate positive votes. It learned a pooled ridge head and regularized language-specific corrections on global, center, and opposing-region contrasts from a frozen DINOv2 3×3 grid. Projection and heads were fitted without the validation paintings. The revealed positives updated the image-only predictions using the mean source residual. The auxiliary probabilities were then blended with the conditional calibration incumbent.

The same 10% blend won each held-out weight-choice diagnostic; paired improvements on the three Train folds were −0.000583, −0.000299 and −0.001180 bits. The released base OOF forecasts were reused, so the comparison does not constitute nested retraining of the entire upstream pipeline. The locked variant worsened local Development log loss from **0.687739** to **0.688431** across all 2,320 official triples. The fixed-weight painting-bootstrap interval for candidate minus incumbent was [−0.00108, +0.00265]. The incumbent was retained. No submission was made.

The experiment uses the Train annotations, the existing spatial feature bank (9×384 DINOv2 regions per painting), and the same title-model OOF and conditional-calibration inputs as the [calibration study](https://github.com/alimisara/artemotion-28/tree/main/research/st2/experiments/2026-12-16/oof-calibration). From that checkout, `PYTHONPATH` includes its root and the calibration directory, and `base69175.zip` is the corresponding local title-model archive. The default run evaluates Train only; the Development result above is from the locked case with `--development`.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
python /path/to/spatial_emotion.py \
  --annotations annotations/artelingo28_train_val.csv \
  --features /path/to/dinov2_st2_spatial_features.npz
```
