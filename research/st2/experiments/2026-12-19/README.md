# ST2: within-style visual contrasts

A frozen DINOv2 spatial feature bank feeds a weighted ridge head for language-adjusted vote logits. The experimental head subtracts each training style's weighted mean from both the features and the target residual before fitting. It does not use style metadata at inference. A matched control omits this centering. Both use the revealed source-panel residual and a fixed 10% blend into the conditional incumbent.

On the three painting-disjoint Train folds, paired log-loss changes for the centered head were +0.001594, +0.001087 and −0.000050 bits (mean +0.000877). The control also worsened the mean (+0.000799). Each of the three largest evaluation styles per fold was then removed entirely from the candidate head's fit, including its PCA and priors. The centered head worsened six of the nine corresponding diagnostic slices. Only the new head was refit with these style exclusions: the incumbent reuses existing painting-disjoint OOF forecasts, so this is not a fully style-disjoint comparison of the full pipeline. The incumbent was retained and no Development labels were scored.

Use the inputs, calibration working directory and Python path of the [spatial auxiliary experiment](../2026-12-17/spatial-auxiliary/README.md), adding its directory to the module search path.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python /path/to/style_invariant.py --annotations /path/to/annotations/artelingo28_train_val.csv \
  --features /path/to/dinov2_st2_spatial_features.npz
```
