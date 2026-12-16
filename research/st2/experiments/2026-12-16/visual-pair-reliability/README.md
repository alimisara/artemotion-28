# ST2 visual conditioning of monotone pair transfer
Each Train fold fits five visual clusters using frozen DINOv2 and SigLIP2
embeddings. Target-specific source-to-target isotonic curves are fit both
within cluster and globally; the support-shrunk difference adjusts the
calibrated reference without refitting it. A matched control uses only
groups with five or more votes. The alternative includes weak target groups
(1–4 same-language Train votes) with weight 0.35 × count / 5. Only officially
revealed votes and unlabeled frozen artwork embeddings enter the prediction.
Curve corrections and calibration weights are compared on three disjoint
Train painting folds; selected recipes are locked before Development.
The title correction is a fixed Development comparator, not input.

Use the same prerequisite ZIPs, OOF and artifact directory as
[monotone pair transfer](../monotone-pairs/README.md), plus the local
frozen DINOv2 and SigLIP2 banks. The aggregate fold JSON checkpoints permit
restarting without repeating completed fits. No submissions or prediction
files are distributed.

```sh
ARTEMOTION_REPO=/path/to/artemotion-28 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python /path/to/visual-pair-reliability/run.py
```

## Result

The Train-selected weak-vote correction scored 0.64612527 on the Train fold mean (reference 0.64652165, eligible-only control 0.64629068), but 0.69585479 on all 2,320 official Development rows across 83 paintings. The calibrated reference and title comparator scored 0.69215293 and 0.69174987. This method was not promoted. The target 0.6800 remains unmet by these Train-selected variants.
