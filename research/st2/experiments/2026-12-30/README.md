# ST2 heteroskedastic beta-binomial regression (30 December)

The binomial likelihood assumes a common Bernoulli probability within an annotation group. The beta-binomial alternative integrates a beta-distributed group probability, allowing overdispersion relative to the binomial. A paired experiment uses exactly the same mean predictor for both arms: fold-local target-language priors, revealed panel slots/moments/support, 16 OpenCLIP PCA components, 27 concept scores, and interactions. For the beta-binomial arm the concentration is a separate regularized function of panel disagreement, support, extremity, target language and image components, bounded between 2 and 80. The grouped log likelihood is divided by the observed group size and weighted by the source-target macro weights. The model uses actual counts only when fitting. Fixed L2 .015 on mean and .025 on concentration; analytic gradient checked by finite differences. No tuning on Development.

Eight simulated fitting masks (seed 139), four fixed holdout masks (seed 815) across three official Train painting-disjoint folds. PCA, concept scaling and language priors are fitted only on the outer fitting paintings; the archived incumbent OOF is used solely for comparison. Both arms are trained independently. Two fixed diagnostic combinations with the incumbent are a .20 probability blend and a .20 beta-minus-binomial logit offset. Promotion requires all-fold improvement and the specified matched-control criterion.

| Train fold | Incumbent | Binomial | Beta-binomial | .20 beta blend | .20 beta-minus-binomial offset |
|---|---:|---:|---:|---:|---:|
| 0 | .6062500 | .6321555 | .6329008 | .6081371 | .6062863 |
| 1 | .6971942 | .7227517 | .7223995 | .6982651 | .6969974 |
| 2 | .6333814 | .6540901 | .6546088 | .6333840 | .6333286 |
| Mean | .6456085 | .6696658 | .6699697 | .6465954 | .6455374 |

All six fits converged. The independent beta-binomial is worse than the matched binomial on two folds; the probability blend is worse than the incumbent on all three. The contrast offset shows a negligible average improvement but fails on fold 0 and does not consistently beat the matched control. Neither variant is promoted; no candidate Development labels scored. The best reference remains .6877389003 on local Development.

## Reproduce

Use repository revision `f6ddd35e84c4988f82daca018b99f312e3b5575a` for the existing Train tables, fold assignments, phase helper modules, archived OOF and the calibration utilities. Copy this experiment's Python script to the local directory below. The existing OpenCLIP bank (1658 identities) is at `results/st2-visual-ablation/openclip_embeddings.npz`, SHA256 `4d42f87d2d466adf9494b9021235dfb11537004af81ec29076ffc5264bc02186`.

```sh
mkdir -p trial/beta_binomial
export PYTHONPATH=.:research/st2/experiments/2026-12-16/oof-calibration
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python trial/beta_binomial/beta_binomial.py cv
```

The script includes an independent prediction path for compatible frozen image features, plus a gated blend path; these were not run on Development because the Train gate failed. They are not a reproduction of the historical upstream DINO/SigLIP/title chain. Only source, documentation and aggregate metrics are distributed here.
