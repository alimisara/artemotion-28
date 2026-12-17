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
co-attention blend is worse.  The [Development report](development_metrics.json) records only the Train-locked recipes:

| Recipe | Development loss |
|:--|--:|
| Calibrated reference | 0.6921529263 |
| Co-attention blend | 0.6969670935 |
| Matched pooled control blend | 0.6966774041 |
| Co-attention-minus-control offset | 0.6923815254 |

None improves the reference. The paired painting-bootstrap interval for the
offset change is approximately [−0.001042, +0.001194], spanning zero.
