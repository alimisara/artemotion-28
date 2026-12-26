# ST2: empirical Bayes transfer with title and image kernels

The hypothesis is that paintings with similar revealed votes, visual features and title text share a conditional vote distribution. Instead of fitting another correction to the incumbent, this model averages observed Train target-language shares over comparable paintings. The target shares are shrunk using three prior pseudo-votes centered on the fitting-fold language mean. A tempered composite Gaussian likelihood of the revealed shares weights comparable paintings, with sampling variance estimated from the fitting vote counts. Missing source observations use a diffuse language prior. For each target, only fitting paintings with that target observed contribute.

Three fixed weighting schemes are compared: revealed-panel likelihood alone, that likelihood with an OpenCLIP cosine kernel (coefficient 8), and both with a title character TF-IDF cosine kernel (coefficient 3). Titles are approximated from the artwork identifier suffix, which is available without captions or hidden labels. The TF-IDF vocabulary and IDF weights are fitted within each Train fold. All three predictions are blended at weight 0.20 with the archived conditional incumbent, using the same official macro weighting on the four Train masks and 1,553 paintings. The upstream incumbent uses archived painting-disjoint OOF inputs; this is not a fully nested refit of the incumbent.

| Fold | Panel blend delta (bits) | Visual blend delta | Visual + title blend delta |
|---|---:|---:|---:|
| 0 | +0.009677 | +0.008881 | +0.008926 |
| 1 | +0.007034 | +0.005703 | +0.006170 |
| 2 | +0.004839 | +0.003874 | +0.003701 |

Visual similarity improves the panel-only control in all folds. The title kernel improves the visual blend only in fold 2, and the combined model worsens the incumbent in every fold. The fixed gate requires improvement over both the visual control and the incumbent in every fold; it fails. No Development labels are scored and no candidate is promoted. The previous local Development reference remains 0.687739.

## Reproduction

Use the public main checkout at f6ddd35e84c4988f82daca018b99f312e3b5575a and the [incumbent replay](https://github.com/alimisara/artemotion-28/tree/main/research/st2/experiments/2026-12-16/oof-calibration) to establish the working directory and Python module path. The script expects the public feature bank at `../results/st2-visual-ablation/openclip_embeddings.npz` relative to the trial working directory (SHA-256 `4d42f87d2d466adf9494b9021235dfb11537004af81ec29076ffc5264bc02186`).

```sh
# Within the trial directory, as used for the incumbent replay
mkdir -p empirical_kernel
PYTHONPATH=..:../research/st2/experiments/2026-12-16/oof-calibration \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python /path/to/empirical_kernel.py
```

The script writes aggregate metrics to `empirical_kernel/train.json`. No sample-level predictions are saved or published.
