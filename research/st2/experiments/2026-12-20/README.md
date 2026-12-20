# ST2: pair-specific reliability under missing reveals

A votes-only candidate estimates regularized slopes and inverse residual variances for each source–target language pair using other Train paintings only. The control uses one pooled slope and equal weights over source residuals. Neither method reads the incumbent forecast when testing simulated removals. Up to two sources are removed from each panel, retaining at least two when available: either the most positive relative to their Train-language priors, or the pairs with the least Train support. Scores with removed sources use the same target rows and weights as the complete-panel diagnostic; this is not the official Development protocol.

The pair-specific estimator improved on the simple votes-only control in all nine fold-by-condition comparisons. But blending 10% of it into the stronger incumbent in the unmodified panels changed Train log loss by +0.002218, +0.001628 and −0.000051 bits. It was not promoted. No Development labels were scored for this candidate. The existing incumbent was independently replayed from its archived inputs, yielding 0.6877389003 on Development.

Run from a calibration working directory arranged as in the [incumbent replay](https://github.com/alimisara/artemotion-28/tree/main/research/st2/experiments/2026-12-16/oof-calibration), with the repository root and calibration module directory on `PYTHONPATH`. No image features are needed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python /path/to/panel_reliability.py
```
