# ST1 supervised DINOv2 visual residuals (December 16, 2026)

A new image component improves the previous [multiclass-stack candidate](DEC16.md)
on Development. The text-only scores and predictions remain unchanged.

| Candidate | Train CV macro-F1 | Dev multimodal macro-F1 | Dev Swahili macro-F1 |
| --- | ---: | ---: | ---: |
| Exact earlier stack | .53581 | .56299 | .55869 |
| Supervised image residual (chosen on Train) | **.53679** | **.56560** | .56077 |
| Caption-conditioned image residual | .53625 | .56518 | **.57078** |

The highest-Train-CV candidate improved each of the three painting-disjoint
Train folds. Its paired painting-bootstrap 95% interval relative to the
earlier multimodal run is [−.00247, +.00678]. The gain is promising but
not statistically conclusive. It passed the local one-sided McNemar
real-vs-decoy check on 7,946 unambiguous official Development pairs
(302 real-only vs. 252 decoy-only; p = .01863, down from .03991 for the
earlier model). The caption-conditioned alternative's decoy p-value
is .00555. Neither is an Evaluation ranking claim.

## Image correction

The histogram text classifier supplied fixed scores. The image network used the DINOv2 Small class token and mean patch features. Each training fold had its own principal components. The comparison covered an image-only residual and a caption-conditioned interaction. The selected configuration used nine epochs, a neural weight of 0.18 and a pooled visual weight of 0.36.
