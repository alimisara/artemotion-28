# ArtEmotion-28 · SemEval 2027 Task 12

This study examines how viewers describe paintings and how sentiment varies across language groups. The three experiments differ in the evidence available at prediction time. ST1 includes the viewer’s caption, ST2 reveals votes from other language groups, and ST3 provides only the painting and the target language.

## Development results

| Experiment | Model | Primary metric | Score |
|:--|:--|:--|--:|
| [ST1 · Emotion classification](research/st1/) | XLM-R, lexical features and DINOv2 | Macro-F1 ↑ | **0.56847** |
| [ST2 · Sentiment transfer](research/st2/) | DINOv2, multilingual E5 and conditional calibration | Log loss in bits ↓ | **0.68774** |
| [ST3 · Image-only sentiment](research/st3/) | SigLIP 2, OpenCLIP and DINOv2 with language calibration | Within-painting Pearson correlation ↑ | **0.48290** |

All scores are local estimates on the development split. The [experimental results](docs/development-results.md) distinguish training-fold comparisons from development measurements.

## Findings

- **ST1.** Adding multilingual scores improved the text-only classifier from 0.55810 to 0.56730. The multimodal model reached 0.56847. Its predictions were more accurate with the correct painting than with a randomly substituted one.
- **ST2.** Shrinking uncertain predictions and adjusting them for the observed votes reduced loss in 18 of 21 target languages relative to the title model.
- **ST3.** Language-specific calibration improved correlation more than the subsequent addition of spatial image features.

## Repository

| Directory | Contents |
|:--|:--|
| [Research](research/) | Model implementations, validation protocols and ablations |
| [Notebooks](notebooks/) | Exploratory analyses and baseline experiments |
| [Baselines](baselines/) | Organizer implementations for the three subtasks |
| [Results](results/) | Predictions, comparison tables and diagnostic figures from earlier runs |
| [Data](annotations/) · [Images](images/) · [Phase inputs](phase_inputs/) | ArtEmotion-28 annotations, paintings and evaluation inputs |

The [ArtEmotion-28 release](https://github.com/artemotion-28/artemotion-28) provides the task definitions, data and scoring protocol. The [license](LICENSE) describes the terms for each component.
