# Bidirectional vote–patch co-attention

A target language attends to official revealed source votes and to DINOv2
patch tokens. Patches and revealed vote tokens exchange context first. The
matched control uses the pooled image vector instead of the patch
interaction. The training partitions are disjoint by painting; visual
projections and typical vote counts are fitted on the training paintings
only. Source count confidence is estimated from the legal revealed fraction
and training data, since a fraction alone does not disclose its exact number
of votes.

`train_metrics.json` records the Train-locked recipes over the three historical
folds and four fixed masks. The co-attention-minus-control offset marginally
improves mean Train loss, by about 0.000011; two of the three folds lose ground. The direct
co-attention blend is worse. Nothing has been promoted or submitted. The [Development report](development_metrics.json) records only the Train-locked recipes:

| Recipe | Development loss |
|:--|--:|
| Calibrated reference | 0.6921529263 |
| Co-attention blend | 0.6969670935 |
| Matched pooled control blend | 0.6966774041 |
| Co-attention-minus-control offset | 0.6923815254 |

None improves the reference. The paired painting-bootstrap interval for the
offset change is approximately [−0.001042, +0.001194], spanning zero.

## Reproduce from a local artifacts directory

Set `ARTEMOTION_REPO` to the `alimisara/artemotion-28` research checkout on
`research/st2-multilingual`. This directory reuses `../reproduce/common.py` on
that branch. Install NumPy, pandas, SciPy, scikit-learn and PyTorch. The
required local artifacts are:

- The calibrated reference ZIP and its matching Train OOF file from the
  [reproduction guide](../reproduce/README.md).
- `openclip_frozen_features.npz`, `siglip2_frozen_features.npz`, and
  `dinov2_st2_features.npz`, indexed by `paintings` with a `features` array.
- `dinov2_st2_spatial_features.npz`, with `paintings` and `patch_mean` (nine
  spatial vectors per painting). The [archived encoder](../archived-sources/encode_dinov2_spatial_st2.py)
  describes the input assets used to make that local cache.

```sh
python /path/to/coattention/test_network.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NET_THREADS=4 \
  ARTEMOTION_REPO=/path/to/alimisara-artemotion-28 \
  python -u /path/to/coattention/bidirectional.py
```

The network unit tests use synthetic inputs and require no images or
annotation files. All predictions and per-fold checkpoints are written to
the local artifacts directory only. A stopped run reuses completed atomic
fold checkpoints. Never commit generated predictions or fold checkpoints.

To independently reconstruct the official Development labels and rescore the
created outputs, run `ARTEMOTION_REPO=/path/to/alimisara-artemotion-28 python /path/to/coattention/check_dev.py` from the same artifacts directory.
