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

## Result

The Train-selected weak-vote correction scored 0.64612527 on the Train fold mean (reference 0.64652165, eligible-only control 0.64629068), but 0.69585479 on all 2,320 official Development rows across 83 paintings. The calibrated reference and title comparator scored 0.69215293 and 0.69174987.
