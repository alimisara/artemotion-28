# ST1 · Swahili multimodal emotion

Verified multilingual Development reference: [TF–IDF + DINOv2 (macro-F1 0.55909)](TFIDF_DINOV2.md). See [alternative ST1 runs](TFIDF_VARIANTS.md) for the Naive Bayes and SigLIP2 comparisons. See [December 16 experiments](DEC16.md) for the multiclass stack (observed Dev macro-F1 0.56299) and the language-conditioned residual. The newer [supervised DINOv2 visual residual](VISUAL_INTERACTION.md) reaches 0.56560 observed Dev macro-F1. The [lexical-neighbour extension](LEXICAL_NEIGHBORS.md) reaches 0.56634 observed multilingual Dev macro-F1. The earlier Swahili pipeline is documented below.


Run the Colab notebook `notebooks/st1_swahili.ipynb` on a GPU. It mounts Drive and persists a configuration manifest, head weights, loss history, metrics, per-class reports, confusion matrices, phase prediction CSVs, and a validated submission ZIP. It uses the ST3-compatible Drive cache at `MyDrive/ArtEmotion-28/image-features`. The text and vision checkpoint files total about 2.6 GB. The frozen feature passes dominate runtime. Reduce `--feature-batch` if GPU memory is limited.

## Proposed model

A frozen AfroXLMR-base encoder produces a unit-normalized masked mean text embedding. A frozen SigLIP 2 encoder produces a unit-normalized painting embedding, cached once per image. Let (h) and (v) denote learned projections of these embeddings. The text logits are (z_T=W h+b), and the multimodal logits are

```text
z_M = z_T + sigmoid(g([h, v])) × r([h, v, h ⊙ v])
```

The gated residual adapts image corrections to each caption–image pair. Either representation can influence the gate. Train the text head first and freeze it while optimizing the multimodal residual, keeping the text comparison fixed. Train each head on all eligible Swahili captions plus 16,000 other-language training captions sampled with seed 42. Follow multilingual training with one adaptation epoch on Swahili. In each stage the inverse-square-root count of the gold class scales its cross-entropy contribution. The first comparison uses fixed epochs and the untouched official Development split. Use `--adapt-epochs 0` for a matched transfer-only ablation.

The notebook exports all 16,114 released Development rows with both required labels. The text head predicts each distinct caption once and reuses the label regardless of image. Local metrics score all 8,057 real Development captions and then report the 372-caption Swahili slice, marking Swahili as a secondary focus under the official all-language model comparison. Synthetic decoys replace each real image with a different held-out painting chosen uniformly using seed 42. The local exact one-sided McNemar test reports real-only and decoy-only correct cases. The official phase input keeps match keys hidden. Use the organizer scorer for official results. [ST1 evaluation](https://github.com/artemotion-28/artemotion-28#st1-cross-cultural-emotion-prediction)

## Measured CPU fallback

The CPU control trains multinomial Naive Bayes on raw caption word counts and logistic regression on spatial RGB histograms, color moments, and luminance edges. Fusion adds 0.5 times the image model log probabilities to the text log probabilities. It uses all official training rows and the original validation split. Run from the repository root.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -B -m research.st1.cpu_control \
  --output /workspace/work/artemotion-st1-cpu-new --seed 42
```

| Run | Swahili macro-F1 | Swahili weighted F1 | Swahili accuracy | All-language macro-F1 |
|---|---:|---:|---:|---:|
| Word-count text | 0.4133 | 0.4293 | 0.4624 | 0.3408 |
| Caption and RGB/edge image | 0.4168 | 0.4341 | 0.4651 | 0.3398 |
| RGB/edge image only | 0.1096 | 0.1454 | 0.1398 | 0.1149 |

Text agreed on 100% of local pairs. On Swahili, the visual fusion gained 0.0034 macro-F1 over text but had one real-only win and three decoy-only wins (one-sided (p=0.9375)). Across languages the corresponding counts were 80 and 73 ((p=0.3139)). The local diagnostics provide insufficient evidence of beneficial image conditioning. The working ZIP is a Development artifact for testing the submission format. The CPU confusion matrices use raw counts and a shared color scale.

![Swahili CPU control confusion matrices](figures/swahili_cpu_confusions.png)

The organizers report all-language Development macro-F1 of 0.550 for XLM-R text-only and 0.535 for XLM-R plus ViT, with 0.522 on their Development decoys. The public baseline README does not give a Swahili-specific number. The reported all-language F1 values use the same split and overall F1 definition. The local paired test uses an independently generated set of decoys. A full same-slice baseline comparison requires baseline output or rerunning its GPU training. [Official baseline](https://github.com/artemotion-28/artemotion-28/tree/main/baselines/st1)

The AfroXLMR and SigLIP 2 Hub metadata were accessible. Their weight requests redirected to `us.aws.cdn.hf.co`, where the Cloud proxy returned HTTP 403. The neural pipeline completed a CPU integration check with synthetic features to exercise head fitting, metrics, and ZIP creation. The real pretrained experiment remains pending Colab model access. [AfroXLMR-base](https://huggingface.co/Davlan/afro-xlmr-base) · [SigLIP 2 base](https://huggingface.co/google/siglip2-base-patch16-224)
