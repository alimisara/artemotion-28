# ST1 December 15 alternative experiments

The [SGD TF–IDF + DINOv2](TFIDF_DINOV2.md) model remains the best observed
overall Development run. These are comparisons, not leaderboard results.
All use official Train labels, three painting-disjoint Train folds for
selection, and the 8,057 scored Development captions in 28 languages.
Dev labels are used for reporting, not choosing the models.

| Model | Text macro-F1 | Multimodal macro-F1 | Multimodal Swahili |
|---|---:|---:|---:|
| Complement Naive Bayes + DINOv2 (control) | .32287 | .34793 | .41459 |
| SGD + NB, uncertainty-gated SigLIP2 | .55115 | .55578 | .57216 |
| SGD + DINOv2 (published reference) | .54999 | .55909 | .55552 |

- **NB control:** smoothed, normalized feature mass inside each emotion vs.
  the pooled alternatives; TF–IDF combines word and character n-grams.
  The DINOv2 correction improves this weak text control.
- **Ensemble:** blend the SGD and NB scores, normalizing each by its
  out-of-fold score scale. Add a visual correction, with more weight
  possible when the strongest two text scores are close. Search single
  and pooled DINOv2/OpenCLIP/SigLIP2 banks on Train; the selected run uses
  SigLIP2 alone (NB weight .125, log-prior shift −.16, visual scale .40).
  It improved all three Train folds vs. its own text-only head. The
  overall Development difference vs. the main DINOv2 run is inconclusive.
- **Image-use check:** on 7,946 identifiable official real/decoy pairs,
  the ensemble's real image won 463 vs. 332 times (one-sided p = 1.91e−6).
- **Unfinished run:** a slower linear SVM sweep stopped before a valid
  Train-cross-validation result. No score is reported.

## Local reproduction

Use the research/st1 checkout, official data in the repository layout,
and the Python versions in [the primary recipe](TFIDF_DINOV2.md).

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -m research.st1.tfidf_variants --variant nb \
      --dino /path/to/dinov2_st2_features.npz --out /tmp/st1-alternatives
    python -m research.st1.tfidf_variants --variant ensemble \
      --dino /path/to/dinov2_st2_features.npz \
      --openclip /path/to/openclip_frozen_features.npz \
      --siglip2 /path/to/siglip2_frozen_features.npz --out /tmp/st1-alternatives

The program refits the text heads and Train folds, then writes an aggregate
JSON and local validated Development ZIP for each variant. All feature banks
are local NPZ files containing arrays named paintings and features. They
are keyed by official painting identifier, never by image ID; they are
not in the repository. The pinned DINOv2 extraction is in the primary recipe.
Exact reproduction of the ensemble's visual inputs uses the original
OpenCLIP (1,636×512) and SigLIP2 (1,636×1,152) banks. Their precise historical
extraction checkpoints were not independently recovered; substituting a
different checkpoint creates a new experiment.

The historical bank SHA-256 checksums are in the aggregate JSON so existing
banks can be recognized. Predictions, per-row scores, official data, images,
weights and feature caches are local products and must stay out of Git history.
