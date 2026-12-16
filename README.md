# ArtEmotion-28 | SemEval-2027 Task 12

We study how the available evidence changes cross-cultural emotion and sentiment prediction: captions and images in ST1, revealed votes in ST2, and images alone in ST3.

| Subtask | Inputs | Primary metric | Start here |
| --- | --- | --- | --- |
| ST1 · Emotion prediction | Caption only, or caption + image | Macro-F1 ↑ | [System](research/st1/TFIDF_DINOV2.md) · [Latest variant](research/st1/VISUAL_INTERACTION.md) |
| ST2 · Sentiment divergence | Image, language pair, revealed source votes | Log loss in bits ↓ | [System and reproduction](research/st2/experiments/2026-12-15/reproduce/README.md) · [0.6917 model and OOF](research/st2/experiments/2026-12-15/title-offset-06917/README.md) |
| ST3 · Image-only sentiment | Image and target language | Cultural contrast ↑ | [System and validation](research/st3/experiments/README.md) · [Latest variant](research/st3/experiments/dec16/ranking/README.md) |

- [Development results and reporting status](docs/development-results.md)
- [System paper outline](docs/system-paper.md)
- [Organizer's task, data, baselines and rules](https://github.com/artemotion-28/artemotion-28)

## Reproduction

Run from this repository unless a task guide specifies a separate artifacts directory. Each guide lists the Python dependencies and the expected feature caches. Obtain data from the organizer repository; do not add generated predictions, embeddings or weights to version control. Use the supplied painting splits or reproduce the documented split seed. Train-fold results, local Development results and official Evaluation results are reported separately.
