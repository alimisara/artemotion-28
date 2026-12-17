# ST1 lexical caption retrieval, December 16, 2026

An experiment starting from the exact [0.56560 supervised image
residual model](VISUAL_INTERACTION.md), rather than the older lexical baseline.
It adds same-language nearest-neighbour evidence about eight emotions to both
the text-only and multimodal scores. The previous visual branch is unchanged.

For each caption, retrieve labeled captions in the same language from
training paintings. The distance uses fold-local TF–IDF of hashed words
or a combined word and character similarity. Neighbours are weighted by
squared similarity above a floor and their label frequencies are smoothed
toward the training language prior. The adjustment uses relative log
probabilities, subtracting the prior. The text-output remains strictly image
invariant, and the multimodal output still uses DINOv2 CLS and mean patches.

Three painting-disjoint training folds determined the representation, neighbourhood size and correction weight.

## Verified Development comparison

| Measure | Prior visual residual | + lexical neighbors |
| --- | ---: | ---: |
| Macro-F1 multimodal, all languages | .56560 | **.56634** |
| Macro-F1 text-only, all languages | .55486 | **.56075** |
| Mean Train-fold macro-F1 multimodal | .53679 | **.54028** |

The settings frozen on Train were eight neighbors, hybrid word/character
retrieval, flat gate and blend weight .30. The earlier ZIP's two CSVs were
reproduced exactly, every Train fold improved, and both new CSVs passed the
official Development format and exact 16,114-ID coverage checks. On 7,946
identifiable official Development real/decoy pairs, the image-use check
had 259 real-only wins vs. 190 decoy-only wins (McNemar p = .000653).
The 95% painting-block interval for the global improvement is
[−.00472, +.00671], so that small gain is not statistically conclusive.
[Aggregate metrics](lexical_neighbor_metrics.json).
