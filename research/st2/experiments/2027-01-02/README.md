# ST2: visually gated finite binomial mixture (2 January)

An independent generative model represents each painting by a mixture over eight latent response profiles. Each profile contains a language-specific positive-vote probability. A constant mixing distribution is the matched control; the multimodal model predicts the mixing probabilities from 20 fold-fitted whitened OpenCLIP principal components and 27 standardized visual concept similarities. The EM updates fit binomial counts from fitting paintings only, with 10 language-prior pseudo-votes per component/language and gate ridge .018 (intercepts .001). Fifty EM steps were fixed in advance; all six trajectories increased monotonically but reached the iteration cap, so convergence is not claimed.

At inference the revealed source shares update the mixture posterior, then each hidden target probability is its posterior predictive mean. Because source denominators are not given, this experiment marginalizes the binomial likelihood over compatible integer counts, weighted by each source language's empirical Train denominator distribution (0.5 smoothing per observed-support count). A future share with no compatible count falls back to a fractional five-vote likelihood. None of the held-out Train shares required this fallback. A numerical unit test compares the likelihood to explicit binomial probabilities.

The three official painting-disjoint Train folds and four held-out masks (seed 815) are compared against the historical conditional incumbent, using exact hierarchical weights. Unlike the supervised masked classifiers, the generative fit uses all eligible language counts of the fitting paintings, and not the held-out ones. The independent prediction never uses the archived forecasts. Those forecasts are joined only for comparison and the predeclared 20% probability blend, or a 20% visual-minus-panel logit correction.

| Train fold | Incumbent | Panel | Visual | Blend | Offset |
|---|---:|---:|---:|---:|---:|
| 0 | .6062500 | .6694528 | .6656469 | .6086108 | .6062601 |
| 1 | .6971942 | .7803593 | .7744120 | .7039895 | .6974839 |
| 2 | .6333814 | .6832658 | .6771206 | .6341730 | .6337240 |
| Mean | .6456085 | .7110260 | .7057265 | .6489244 | .6458227 |

Visual gating improves on its matched independent control in every fold, but all candidates fail the incumbent gate. The finite-profile assumption may be too restrictive for continuous painting-specific response patterns. No Development labels were read for scoring, no model was promoted, and no leaderboard submission was made. The local Development reference stays .6877389003. The prior model's full blind upstream inference remains unverified.

## Reproduce

Use main revision `f6ddd35e84c4988f82daca018b99f312e3b5575a` for the existing eligible-vote tables, official fold assignments, helpers and archived incumbent OOF files. The OpenCLIP bank is `results/st2-visual-ablation/openclip_embeddings.npz`, SHA256 `4d42f87d2d466adf9494b9021235dfb11537004af81ec29076ffc5264bc02186`. Copy this experiment's scripts into `trial/latent_classes/` in that checkout. Requires numpy, scipy, pandas and scikit-learn.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=.:research/st2/experiments/2026-12-16/oof-calibration
python trial/latent_classes/test_mixture.py
python trial/latent_classes/conditional_mixture.py cv
sha256sum trial/latent_classes/train.json
```

The CV replay matched byte-for-byte, SHA256 `c0ccf075b0fcacd9d373cb3bf90cc83a448599cf47b345def9c8024dbdc7738d`. The optional `development` command refuses to run unless a candidate passed the Train rule. Only source, reproduction instructions and aggregate metrics are supplied; no new row-level predictions, feature banks or weights.
