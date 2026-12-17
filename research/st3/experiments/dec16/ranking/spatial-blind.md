# Split-independent spatial correction

This entry point isolates the last stage of the matched spatial model. It fits the spatial and global arms on official Train votes and uses only the requested phase keys, feature banks, and a calibrated prediction archive for the same phase. It does not fit or select on Development votes. The blend is fixed at 0.20. Fallbacks retain the calibrated anchor's probability for the affected rows and are counted in the aggregate output.

A Development replay over all **849 pairs**, with **1,553 training paintings** and **two fallback rows**, matched the earlier spatial predictions to (1.11 \times 10^{-16}) maximum absolute probability difference. The matching step uses saved predictions, not gold labels. This is not an Evaluation score or a complete Evaluation pipeline: a same-phase calibrated anchor and compatible visual banks still need to be generated for new artworks.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m research.st3.experiments.dec16.ranking.spatial_blind \
  --repo . --features /path/to/local-caches --phase dev \
  --anchor /path/to/ST3_Development_Calibration_Culturelle.zip \
  --compare-development /path/to/ST3_Development_Calibration_Spatiale.zip
```
