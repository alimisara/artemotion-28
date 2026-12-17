# ST1 baseline: XLM-R + ViT

The reference baseline for Subtask 1 (eight-way emotion prediction). XLM-R
encodes the caption, ViT encodes the painting; their `[CLS]` vectors are
concatenated and fed to one linear layer. Both encoders are fine-tuned.

It is trained twice, as ST1 requires: **text-only** (XLM-R alone) and
**multimodal** (XLM-R + ViT). An optional **image-only** run (ViT alone) shows
how much the painting says on its own.

## Results (development data)

F1-Macro computed per language, then averaged over the 28 languages — the
official ST1 metric.

| Run | F1-Macro |
|---|---|
| Text-only | 0.550 |
| Multimodal | 0.535 |
| Multimodal, on the decoy rows of the dev input file | 0.522 |
| Multimodal, val images shuffled at random (`summarize.py`) | 0.524 |
| Image-only | 0.161 |

The two shuffled-image rows differ because the decoys always pair a caption
with a *different* painting's image, as Codabench's image check does, while a
random shuffle sometimes leaves an image with its own painting. Multimodal
beats text-only in 9 of the 28 languages. On the dev input file the
text-only run labels every caption and its decoy identically, and the
multimodal run scores lower on decoys than on real rows, so both pass the
checks described in the main README.



[Original implementation and configuration](https://github.com/alimisara/artemotion-28/tree/290e1979614985eb0338084616b00beabce637e7/baselines/st1)
