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

Select retrieval representation, neighbourhood size, gate and blend on three
painting-disjoint Train folds only. Require real-vs-decoy separation on the
synthetic Train diagnostics. The selected recipe is scored on official
Development only after these settings are fixed. Each final prediction ZIP
contains the two required files and every official phase ID.

## Reproduction

Use the [pinned DINOv2 patch encoder and the local lexical score
preparation](VISUAL_INTERACTION.md) from this same branch.

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      python -m research.st1.lexical_neighbors --root . \
        --prior-artifacts /tmp/st1-lexical \
        --dino /tmp/st1-with-patches/dinov2_168.npz \
        --out /tmp/st1-neighbors

Optionally pass the earlier local Development ZIP via --anchor-zip to
assert that its two CSVs match regenerated predictions byte for byte.
The runner rebuilds the feature hashes without a cache by default.
An optional --historical-hash-cache path uses historical local hash
arrays after shape and fixed sampled caption checks; these arrays are
not needed if starting from the official annotations. Dependencies and
version notes are in the primary visual recipe.

Keep all artifacts outside Git: the branch stores source, this note and
aggregate metrics only. It makes no Evaluation leaderboard claim.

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
See [the aggregate result](lexical_neighbor_metrics.json).
