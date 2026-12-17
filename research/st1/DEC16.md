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

## Nonlinear score combination

A shallow histogram-based classifier combined lexical scores, class priors, language and caption length. The blend weight was 0.45 and the visual correction weight was 0.36. Training macro-F1 increased from 0.53304 to 0.53581. Development macro-F1 reached 0.55486 for text and 0.56299 for text with images.

[Classifier results](dec16_stack_metrics.json) · [Language calibration](dec16_language_metrics.json)
