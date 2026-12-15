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

- Fit an averaged logistic SGD classifier on sublinear TF–IDF of hashed
  character 2–5-grams, word 1–2-grams, and a language indicator. Training
  weights account for language coverage and within-language class imbalance.
- Use frozen Meta DINOv2 ViT-S/14 CLS image vectors. A ridge head and cosine
  weighted nearest-neighbor estimates produce an eight-class visual
  correction relative to the training prior. Add that correction to the
  text scores, with one global scale.
- Fit IDF, class priors, classifiers and visual correction using only the
  official Train paintings (152,447 scored captions). Choose the prior
  shift and visual scale in three Train-only splits separated by painting.
  The image coverage follows the existing 1,654-painting feature recipe:
  the eligible Train painting keys plus the ST2 Dev image keys, without
  using ST2 Development targets. Images without a cached vector receive no
  visual correction.
- Fit on all Train rows once after selecting settings. Score 8,057
  Development annotations with the official per-language macro-F1 rule.
  Generate both required predictions files for all 16,114 phase IDs. Decoys
  are never marked or identified during inference; pair reconstruction is an
  independent post-hoc check for recognizable official Development pairs.

## Reproduce locally or in Colab

Run from the repository root. The data/images must be present in the
official layout. The reference CPU fit used Python 3.12, NumPy 2.3.5,
pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and Pillow 13.0.0.
Install PyTorch (CPU is sufficient) separately for image extraction.

Second step can reuse a compatible local visual bank. To rebuild it, obtain
the [official Meta DINOv2 source](https://github.com/facebookresearch/dinov2)
and ViT-S/14 weights locally. These commands use only public resources
and do not write or upload anything to GitHub beyond the requested checkout.

    git clone https://github.com/facebookresearch/dinov2.git /tmp/st1-dinov2
    git -C /tmp/st1-dinov2 checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
    curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth \
      -o /tmp/st1-dinov2-vits14.pth

    python -m research.st1.encode_tfidf_dino \
      --source /tmp/st1-dinov2 --weights /tmp/st1-dinov2-vits14.pth \
      --out /tmp/st1-output/dinov2_168.npz

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      python -m research.st1.tfidf_dino \
        --embeddings /tmp/st1-output/dinov2_168.npz --out /tmp/st1-output

    python -m research.st1.tfidf_dino_decoy_audit \
      --zip /tmp/st1-output/ST1_Development_TFIDF_DINOv2.zip

The encoder pins the source revision and verifies the public weight file
checksum. The trainer and audit are independent of PyTorch once features
have been generated. Exact labels can vary across package/BLAS versions;
compare the score, schema, coverage and real/decoy test, not only the ZIP hash.
The ZIP, predictions, annotations, images, weights and feature cache are
local products, not files to commit.
