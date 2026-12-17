# ST3 baseline: CLIP features with language-specific weights

The reference baseline for Subtask 3. Each painting is embedded once with a
frozen [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32).
A logistic regression predicts a language's positive share from the image
embedding, the language, and their interaction, so the same visual feature can
push different languages in different directions. Each training pair
contributes its positive and negative annotators as weighted examples.

## Results (development data)

Within-painting cultural contrast is the ranking metric (higher is better);
log loss is reported alongside.

| System | Contrast | Log loss |
|---|---|---|
| Predict 0.5 everywhere | 0.000 | 1.000 |
| Target-language prior alone | 0.364 | 0.868 |
| CLIP features, same image weights for every language | 0.370 | 0.766 |
| **CLIP features with language-specific weights (this baseline)** | **0.448** | **0.750** |



[Original implementation and configuration](https://github.com/alimisara/artemotion-28/tree/290e1979614985eb0338084616b00beabce637e7/baselines/st3)
