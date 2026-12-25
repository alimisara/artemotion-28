# ST2: robustness to revealed-panel composition

The experiment compares ordinary weighted binomial residual calibration with a group-robust objective around the conditional incumbent. The groups are defined exclusively from Train: panels of 1–3, 4–5 or 6+ revealed languages crossed with whether the target language occurs in fewer than 500 fitting paintings. This yields six environmental slices. No Development frequencies or labels are used in fitting or grouping.

Both calibrators use the same bounded features: archived calibration features, target-language indicators, revealed source residuals and missingness, panel summaries, 16 Train-fitted OpenCLIP PCA components and 27 standardized semantic similarities. The objective uses the official macro weights; the robust variant combines half the ordinary mean excess binomial negative log likelihood and half the temperature-0.005 smooth maximum of the six group excess risks. Excess risk is relative to the fixed incumbent, so groups with inherently high entropy do not automatically dominate. Both fits use ridge 0.025.

| Fold | Ordinary calibration delta (bits) | Robust delta (bits) | Worst ordinary group delta | Worst robust group delta |
|---|---:|---:|---:|---:|
| 0 | +0.000145 | -0.000242 | +0.003720 | +0.002329 |
| 1 | -0.000808 | -0.000944 | -0.000135 | +0.000283 |
| 2 | +0.001751 | +0.001340 | +0.005015 | +0.003010 |

The robust model improves mean loss relative to the ordinary matched control in every fold, but fails to beat the incumbent on fold 2 and increases the worst group change on fold 1. The prespecified gate requires both an improvement over the incumbent and a non-worsening worst-group change relative to ordinary calibration on every fold. It fails; Development is not scored. Groups are slices of the same painting-disjoint OOF samples, not independent datasets; the upstream archived OOF predictions are reused rather than retraining the entire upstream pipeline.

## Reproduction

Follow the [incumbent replay](https://github.com/alimisara/artemotion-28/tree/main/research/st2/experiments/2026-12-16/oof-calibration) for the working directory and Python module path. Use the public feature bank from main, `results/st2-visual-ablation/openclip_embeddings.npz` (SHA-256 `4d42f87d2d466adf9494b9021235dfb11537004af81ec29076ffc5264bc02186`).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python /path/to/robust_panel.py \
  --bank /path/to/results/st2-visual-ablation/openclip_embeddings.npz
```

The optional `--development` path is guarded by the Train criterion. Only aggregate statistics are included in this directory; the Development reference is unchanged at 0.687739.
