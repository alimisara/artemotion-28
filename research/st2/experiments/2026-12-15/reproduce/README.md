# ArtEmotion-28 ST2: December 15 Development experiments

We predict each hidden target-language sentiment share from the artwork and
the complete panel of **officially revealed** source-language shares. We
select variants using three non-overlapping Train painting folds (four fixed
simulated test masks per painting, seed 815). Development is a separate
diagnostic on 2,320 triples covering 83 paintings, not a model selection split
and not the final Evaluation. The scorer is the organizer-compatible
hierarchical log loss in bits per annotator; lower is better. The paired
bootstrap resamples paintings, not individual triples.

| Variant | Development | Interpretation |
|:--|--:|:--|
| DINOv2 rank-8 reference | 0.692651975 | Original comparator |
| Preset revealed-vote-coherence calibration | 0.692152926 | Improved all three Train folds; modest Development change (delta CI −0.001807 to +0.000673) |
| Count-aware visual covariance blend | 0.697162878 | Did not improve Development |
| Binomial logistic-normal conditional blend | 0.693784440 | Did not improve Development |
| Joint image/panel kernel blend | 0.692884507 | Did not improve the calibrated reference |
| Art-style group-robust kernel blend | 0.692910993 | Did not improve the calibrated reference |
| Art-style group-robust differential | 0.692136740 | Negligible point gain; two Train folds worse |
| Identifier-title correction | 0.691749865 | Development improvement only; all three Train folds worse |

The public files are source and aggregate
metrics only. No row-level predictions, model weights, feature caches, or
annotation files are distributed here.
