# ST1 supervised DINOv2 visual residuals (December 16, 2026)

A new image component improves the previous [multiclass-stack candidate](DEC16.md)
on Development. The text-only scores and predictions remain unchanged.

| Candidate | Train CV macro-F1 | Dev multimodal macro-F1 | Dev Swahili macro-F1 |
| --- | ---: | ---: | ---: |
| Exact earlier stack | .53581 | .56299 | .55869 |
| Supervised image residual (chosen on Train) | **.53679** | **.56560** | .56077 |
| Caption-conditioned image residual | .53625 | .56518 | **.57078** |

The highest-Train-CV candidate improved each of the three painting-disjoint
Train folds. Its paired painting-bootstrap 95% interval relative to the
earlier multimodal run is [−.00247, +.00678]. The gain is promising but
not statistically conclusive. It passed the local one-sided McNemar
real-vs-decoy check on 7,946 unambiguous official Development pairs
(302 real-only vs. 252 decoy-only; p = .01863, down from .03991 for the
earlier model). The caption-conditioned alternative's decoy p-value
is .00555. Neither is an Evaluation ranking claim.

## What changed

1. Preserve the Train-only December 16 histogram text stack and retain its
   pooled DINO ridge/nearest-neighbour image scores in both selected recipes.
2. Concatenate frozen DINOv2 small CLS representations and mean patch-token
   features. Fit PCA using only the training paintings within each fold.
3. Train a regularized shallow neural image residual against the emotion
   labels and frozen text scores. Compare a caption-independent visual
   correction against a low-rank, caption-conditioned interaction. That
   interaction can alter which image evidence influences a class, based on
   the lexical meaning of the caption.
4. Select epoch, neural weight and pooled image weight using Train folds
   only, rejecting candidates without significant real-vs-decoy difference
   on synthetic Train decoy checks. Refitting and external Development
   metrics happen after fixing the configuration. The simpler image
   residual is the Train-selected global candidate (epoch 9, neural
   weight .18, pooled weight .36).

## Reproduce locally

Requires the official data in the checkout's normal layout, the versions in
[the primary recipe](TFIDF_DINOV2.md), and PyTorch CPU (the historical
experiment used PyTorch 2.7.1+cpu). Keep the feature and output locations
outside Git.

    python -m research.st1.encode_tfidf_dino \
      --source /tmp/st1-dinov2 --weights /tmp/st1-dinov2-vits14.pth \
      --out /tmp/st1-with-patches/dinov2_168.npz --include-patches

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      python -m research.st1.dec16_prepare_scores --out /tmp/st1-lexical

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      python -m research.st1.visual_interaction --root . \
        --prior-artifacts /tmp/st1-lexical \
        --dino /tmp/st1-with-patches/dinov2_168.npz \
        --out /tmp/st1-visual-results

Optionally supply the earlier stack's local Development ZIP via
--anchor-zip to verify that its two output CSVs reproduce byte-for-byte.
The new runner validates both runs and 16,114 phase IDs in each ZIP;
text-only inference is invariant to the real/decoy image. Reported scores
use 8,057 real Development labels and all 28 languages. Code and
[aggregate metrics](visual_interaction_metrics.json) only are committed,
not phase scores, images, embeddings, weights, sample IDs or predictions.
