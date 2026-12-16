# ST1 December 16: language-conditioned fusion and score calibration

The primary [SGD + DINOv2](TFIDF_DINOV2.md) Development model scores 0.55909
macro-F1. Reproduction here checks that the original and reconstructed text
and multimodal CSVs match if the original local archive is available.

## Language-conditioned residual

A per-language ridge correction predicts how the emotion profile for a
painting and language differs from a pooled image prior adjusted for that
language's marginal frequencies. The model shrinks sparse language/painting
counts toward the pooled estimate. A separate addition calibrates the
class-wise intercepts of the text and multimodal arms towards macro-F1,
when the training folds support it. The public ranking measure uses the
multimodal arm; the text arm remains deterministic and has no image input.

| Variant | Train balanced-fold F1 | Dev macro-F1 |
| --- | ---: | ---: |
| Published reference | .53304 | .55909 |
| F1 calibration only | .53440 | .56010 |
| Language-conditioned residual only | .53390 | .55906 |
| Both (chosen solely on Train folds) | .53558 | .55958 |

The Train-selected gain on Dev was +.00049, with a paired painting bootstrap
95% interval of [−.00283, +.00512]. The calibration-only model's somewhat
higher overall score did not pass the 5% McNemar decoy check on the 7,946
unambiguous reconstructed official Development pairs (p = .05229).
The combined model passed that local check (p = .02317). These do not
justify replacing the primary model.

## Local entry points

Use this branch checkout with the official annotation, image and phase layout.
See the [primary recipe](TFIDF_DINOV2.md) to recreate the DINO bank. Set an
explicit path for a local, ignored output directory.

    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
    python -m research.st1.dec16_prepare_scores --out /tmp/st1-lexical
    python -m research.st1.dec16_language_calibration \
      --root . --prior-artifacts /tmp/st1-lexical \
      --dino /tmp/st1-output/dinov2_168.npz --out /tmp/st1-dec16
    python -m research.st1.dec16_multiclass_stack \
      --root . --prior-artifacts /tmp/st1-lexical \
      --dino /tmp/st1-output/dinov2_168.npz --out /tmp/st1-dec16

The first command generates Train out-of-fold lexical scores and scores
for Development queries with the fully fitted Train heads. They are local
intermediate records, not checked in. Use the same exact public data revision
and writing order as the original run. Do not commit model score matrices,
feature caches, individual predictions, or output ZIPs. The aggregate
results below and the local no-leakage checks concern Development only;
no Evaluation score or ranking is asserted.

The lexical base heads are fit within the original three painting-disjoint
Train folds. Calibrators/stackers themselves cross-fit on other Train folds'
out-of-fold predictions. These second-level Train scores are for choosing
settings, not an independent estimate of generalization. Official Dev is
loaded for scoring after settings are fixed. The real/decoy audit only checks
pairs with unambiguous labels and exact caption/language/painting matches.

## Nonlinear multiclass score stack

Starting from the same word/character SGD scores, fit a second-stage
multiclass model to the normalized SGD and complement NB scores, their
interactions, the class priors and language, and caption length. Compare a
regularized multinomial model against shallow histogram boosting using the
Train folds. The chosen configuration averaged 0.53581 Train macro-F1
multimodal (0.53304 reference; all three folds improved) and used shallow
histogram boosting, 0.45 stack blend and 0.36 DINO residual weight.
See the [stack aggregate](dec16_stack_metrics.json) and
[language/calibration aggregate](dec16_language_metrics.json).

| Result | Text macro-F1 | Multimodal macro-F1 |
| --- | ---: | ---: |
| Published reference | .54999 | .55909 |
| Multiclass stack + DINOv2 | .55486 | **.56299** |

The image-use check on 7,946 identifiable official Development pairs was
268 real-only wins vs. 228 decoy-only wins (one-sided McNemar p = .03991).
Every phase ID (16,114) is covered, and text predictions remain invariant
to image changes. The paired painting-bootstrap 95% interval for
multimodal improvement is [−.00170, +.01174], so 0.56299 is a promising
observed score, not a statistically reliable or official ranking gain.
