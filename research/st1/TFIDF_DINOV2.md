# ST1 multilingual Development: TF–IDF + DINOv2

This is the December 15, 2026 all-language Development experiment. It is separate
from the earlier Swahili-focused neural experiments and is not an Evaluation
score or an official submission.

## Results

| Development run | Macro-F1 (28 languages) |
| --- | ---: |
| Text only (word/character TF–IDF) | 0.54999 |
| Multimodal (same text + DINOv2 visual correction) | **0.55909** |
| Organizers' published multimodal reference | 0.535 |

Adding the visual correction improved macro-F1 by 0.00910 in this run. The
95% paired painting-block bootstrap interval for that difference was
[0.00286, 0.01412]. On the 7,946 unambiguous official real/decoy pairs,
220 were correct only with the real image and 168 only with the decoy
(one-sided McNemar p = 0.00477). The aggregate metrics and the two
different decoy diagnostics are in [tfidf_dino_metrics.json](tfidf_dino_metrics.json).
The organizers' reference is from their [published ST1 baseline](https://github.com/artemotion-28/artemotion-28/tree/main/baselines/st1)
and is not a paired comparison against our system.

## Method and split

The averaged logistic model used sublinear TF-IDF for character sequences of length two to five, word unigrams and bigrams, and a language indicator. Sample weights reflected language coverage and within-language emotion frequencies.

Ridge regression and cosine neighbours estimated a correction from frozen DINOv2 ViT-S/14 class tokens. Three training folds held out entire paintings. The final fit used all 152,447 training captions.
