# Development results

These are local Development results, not leaderboard positions or official Evaluation results. Use the same scoring implementation and coverage when comparing models.

| Track and metric | Reference | Candidate | Interpretation |
| --- | ---: | ---: | --- |
| ST1 text-only macro-F1 ↑ | 0.550 (organizer, rounded) | 0.54999 (TF–IDF) | Text-only companion run |
| ST1 multimodal macro-F1 ↑ | 0.535 (organizer, rounded) | 0.55909 (TF–IDF + DINOv2) | +0.00910 against our paired text-only run; real/decoy audit included |
| ST2 log loss ↓ | 0.69265 (rank-8 DINOv2) | 0.69215 (revealed-vote agreement calibration) | Improved all three Train folds; paired Development interval includes zero |
| ST2 log loss ↓ | 0.69215 | [0.69175 (title correction; code and OOF)](../research/st2/experiments/2026-12-15/title-offset-06917/README.md) | Exploratory result; worse on all three Train folds, not the Train-supported reference |
| ST3 cultural contrast ↑ | 0.46383 (previous image model) | 0.47477 (extra Train votes) | Four Train folds improve; paired Development interval includes zero; secondary log loss worsens |

[ST1 sources and metrics](../research/st1/TFIDF_DINOV2.md) · [ST2 experiment archive](../research/st2/experiments/2026-12-15/ARCHIVE.md) · [ST3 sources and metrics](../research/st3/experiments/README.md)

## 16 December: latest validated candidates

| Subtask | Variant | Development | Interpretation |
| --- | --- | ---: | --- |
| ST1 | [Lexical neighbors + DINOv2](../research/st1/LEXICAL_NEIGHBORS.md) | **0.56634** multimodal / **0.56076** text macro-F1 | Previous 0.56560 / 0.55486. All three Train folds improve and the local real-vs-decoy test passes (p=0.00065). Paired multimodal gain interval includes zero. |
| ST3 | [Matched spatial correction + language calibration](../research/st3/experiments/dec16/ranking/README.md) | **0.48290** contrast / **0.76290** log loss | Previous 0.48182 / 0.76351. Improves three of four Train folds. Nominal paired contrast gain interval [−0.00064, +0.00289]. |

## 16 December: previous submissions and candidates

| Subtask | Variant | Development | Interpretation |
| --- | --- | ---: | --- |
| ST1 | [Supervised DINO image residual](../research/st1/VISUAL_INTERACTION.md) | 0.56560 macro-F1 | 0.56299 before the change; all three Train folds improved. Official-pair local decoy test p = 0.0186; paired interval for the F1 gain includes zero. |
| ST3 | [Language-specific probability calibration](../research/st3/experiments/dec16/ranking/README.md) | 0.48182 cultural contrast | 0.47539 before the change; all four outer Train folds improved. Unadjusted paired Development contrast gain 95% interval [+0.00053, +0.01250]. Log loss 0.76351 vs 0.76396. |
| ST3 | Spatial DINO features | 0.47674 cultural contrast | Alternative; log loss 0.76332. Paired contrast interval includes zero. |

The validated Development archives are not final Evaluation submissions.

## 16 December: earlier comparisons

| Subtask | Train-selected variant | Development | Decision |
| --- | --- | ---: | --- |
| ST1 | [Multiclass score stacking with DINOv2](../research/st1/DEC16.md) | 0.56299 macro-F1 | +0.00390 vs 0.55909, all three Train folds improved, but the paired 95% interval includes zero. Exploratory candidate. |
| ST2 | [Monotone paired-vote transfer](../research/st2/experiments/2026-12-16/monotone-pairs/README.md) | 0.69216 log loss | No gain over 0.69215. |
| ST2 | [Visual clustering with partially weighted weak votes](../research/st2/experiments/2026-12-16/visual-pair-reliability/README.md) | 0.69585 log loss | Improved mean Train loss, but worse on Development. |
| ST3 | [Language-coupled regularization](../research/st3/experiments/dec16/README.md) | 0.47539 contrast | All four Train folds improved, but the paired interval includes zero; secondary loss 0.76396 vs 0.76340. Exploratory candidate. |

Report the number of scored languages and examples for each track. Include the ST1 text-only and multimodal runs, ST2 log loss on identical triples, and ST3 cultural contrast alongside secondary log loss. The Development-tuned ST2 calibration is an audit example, not a held-out result or an Evaluation candidate. 

## ST2 calibration follow-up

[Train OOF calibration, training scripts and predictions](../research/st2/experiments/2026-12-16/oof-calibration/README.md) reduced local Development loss from 0.691750 to 0.688480 and then 0.688452. Both searches improved each Train fold relative to their immediate starting point. Earlier Development analysis informed this calibration family, and the last change has a paired interval spanning zero.

[Conditional calibration](../research/st2/experiments/2026-12-16/oof-calibration/README.md#conditional-calibration) improved all three Train folds and reduced local ST2 Development loss to 0.687739 on 2,320 triples. The paired interval against 0.688452 includes zero.

[Language effects and stability](../research/st2/experiments/2026-12-16/oof-calibration/README.md#language-effects-and-stability) recorded 0.687964 on Development. Conditional calibration remains ahead at 0.687739. A separate smooth calibration failed the Train stability check and was not evaluated on Development.
