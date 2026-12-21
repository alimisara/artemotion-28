# ST2: reliability-conditioned calibration

This experiment uses the pairwise residual variances from the [missing-reveal study](../2026-12-20/README.md) as uncertainty features, not as a replacement probability. For each target, the mean and minimum log reliability of the revealed source languages are interacted with the forecast shift and panel surprise. Their linear contribution beyond ordinary source count and disagreement is estimated with fixed ridge regularization (0.1) around the existing conditional model.

Each outer painting fold is excluded from the pair reliability estimates and the residual calibration fit. Reliability is cross-fitted again for the coefficient-fitting rows. The upstream forecasts and panel nuisance covariates reuse the archived painting-disjoint OOF inputs; this does not constitute nested retraining of the entire model. Candidate-minus-incumbent Train loss changes were +0.00000214, +0.00010218 and −0.00000362 bits. The correction failed the all-fold improvement gate, so no Development labels were scored.

Use the same working directory and Python path as the missing-reveal study. Also put the directory containing its `panel_reliability.py` on `PYTHONPATH`.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python /path/to/reliability_calibrate.py
```
