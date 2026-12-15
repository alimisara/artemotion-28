# Focused DINOv2 + SigLIP2 ST2 comparison

This experiment isolates visual encoder complementarity under a matched
model: DINOv2-S only, SigLIP2 only, an equal arithmetic sum of the kernels
(evidence from either encoder), and their equal geometric mean (agreement).
The image kernel is coupled to the same similarity over all officially
revealed votes. Every head shares the same landmarks, labels, masks and
regularization search. Image banks are normalized by cosine similarity.
Missing visual data is excluded from each single-encoder kernel; fused
kernels fall back to the available encoder. All Development paintings have
both banks. The optional complete-case report compares the unchanged
Train-locked outputs on the exact subset where both encoders are available.

The mixed-kernel interaction compares the jointly fit head with an equally
weighted logit average of the two independently fit single-encoder heads.
Its difference is added to the calibrated reference. Blend/interaction
weights are fixed grid choices selected across three painting-disjoint
Train folds only. Each family is reported once on Development; no new
parameter or model is selected on that set. The comparator is the prior
Train-selected calibration, **0.6921529263** on official Development. This
test does not use the Development-tuned 0.679973 experiment.

## Replay locally

Set `ARTEMOTION_REPO` to the checkout of `alimisara/artemotion-28`, branch
`research/st2-multilingual`. Run from a separate writable artifacts directory.
Use the local files and prerequisites from the
[reproduction guide](../reproduce/README.md): the calibrated Development ZIP,
its matched OOF file, and the frozen DINOv2 and SigLIP2 banks. The shared
production utility `kernel_regression.py` also expects the earlier OpenCLIP,
DINOv2 high-resolution, and DINOv2 base banks at import, even though this
experiment replaces its pooled visual kernel. Those banks are not used by
the four compared heads. No feature banks or predictions are checked in.

```sh
export ARTEMOTION_REPO=/path/to/alimisara-artemotion-28
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python /path/to/encoder-complementarity/encoder_fusion.py
python /path/to/encoder-complementarity/complete_case.py
```

The experiment stores atomic fold checkpoints in local `st2dec16fusion/`
and reuses them after interruption. Keep that directory's generated
prediction files out of Git. The public JSON summaries contain only
aggregate loss and uncertainty. No submission is made.

## Locked results

| Recipe | Train fold mean | Official Development |
|:--|--:|--:|
| Calibrated reference | 0.64652165 | 0.69215293 |
| DINOv2 only, blended with reference | 0.64772351 | 0.69231619 |
| SigLIP2 only, blended with reference | 0.64769885 | 0.69241960 |
| Arithmetic fusion, blended with reference | 0.64771340 | 0.69237260 |
| Agreement fusion, blended with reference | 0.64771512 | 0.69237190 |
| Arithmetic interaction | 0.64652270 | 0.69215361 |
| Agreement interaction | 0.64651940 | 0.69214311 |

The agreement interaction changed Development loss by −0.00000982 (paired
painting bootstrap 95% interval [−0.00006363, +0.00005634]). The other
fusion arms did not beat the reference. Neither direct fusion beat both
single-encoder controls. The target 0.6800 was not reached, and this experiment
does **not** replace the reference.

The 1,553 Train paintings with both encoders cover all 1,553 scoreable masked
Train paintings, and all 83 Development paintings have both encoders.
Complete-case scores therefore match the locked Train scores exactly. This
sensitivity is a rescore, not a separate model fit. The independent
`verify_development.py` joins regenerated gold labels from official annotations
to all 2,320 Development keys and rescores each locked output. Use
`PYTHONPATH="$ARTEMOTION_REPO"` when invoking this verifier (arguments:
research checkout, local scored CSV, then one or more score column names).
