# ST2: revealed-panel robustness gate

This Train-only follow-up tested whether the spatial eight-emotion head complemented the incumbent when restricted by the number of revealed languages or by disagreement in the revealed positive shares. Thresholds were fixed at four languages and a standard deviation of 0.25. A rule used a 10% auxiliary blend when the gate opened; otherwise it left the incumbent unchanged. The diagnostic uses naturally occurring panels, not downsampled reveals. All comparisons reuse the same upstream OOF forecasts and are not fully nested retraining.

For each held-out painting fold, a gate was admissible only if it did not worsen loss in any of the four marginal strata in the other two folds. Two choices retained the incumbent. The third selected low disagreement, reducing overall loss by 0.000922 bits in its held-out fold but increasing it by 0.000696 bits for small panels in that fold. No gate passed the robustness check. No Development labels were scored and no submission was made.

Use the same checkout, working directory, spatial feature bank, baseline OOF forecasts and calibration dependencies as the [spatial auxiliary experiment](../2026-12-17/spatial-auxiliary/README.md). Add its directory to `PYTHONPATH` for the import of `spatial_emotion`. From the calibration working directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python /path/to/panel_gate.py --annotations /path/to/annotations/artelingo28_train_val.csv \
  --features /path/to/dinov2_st2_spatial_features.npz
```
