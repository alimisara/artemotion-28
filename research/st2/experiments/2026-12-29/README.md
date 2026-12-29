# ST2 independent histogram boosting (29 December)

A direct conditional binary model trained from eligible Train votes, with no archived prediction used at inference. The two arms share a 110-iteration histogram gradient booster (15 leaves, learning rate .07, minimum leaf size 120, L2 8). The panel features contain target language, fitting-set prior, revealed language slots and panel moments. The multimodal arm adds 32 whitened OpenCLIP principal components, 27 frozen concept similarities, and 16 character TF-IDF/SVD components of the public painting identifier. PCA and title transforms are fitted within each outer fitting partition. Eight training masks (seed 139), four fixed holdout masks (seed 815), three painting-disjoint folds; the fractional binomial outcome is represented by two weighted Bernoulli rows, using the hierarchical source-target macro weights. The historical OOF predictions are used only to calculate the comparison scores, never to construct model inputs.

| Train fold | Incumbent | Panel | Multimodal | 20% multimodal + incumbent (diagnostic) |
|---|---:|---:|---:|---:|
| 0 | .606250 | .632026 | .619709 | .604668 |
| 1 | .697194 | .715717 | .708456 | .695413 |
| 2 | .633381 | .665111 | .656355 | .634165 |
| Mean | .645609 | .670951 | .661507 | .644749 |

Multimodal beats its matched panel control on every fold, but loses to the conditional incumbent on all three folds. The fixed 20% diagnostic blend regresses on fold 2 and was not evaluated on Development. The independent multimodal arm was locked on Train for the inference-readiness check, not promoted. Its fresh fitted Development ZIP scores .7290919742 (2,320 triples, 83 paintings, 21 target languages), worse than the existing .6877389003. No submission and no change to the reference.

## Reproduce

Use repository revision `f6ddd35e84c4988f82daca018b99f312e3b5575a` for the existing public Train vote tables, masks, helper modules and available frozen bank. Copy this experiment's Python script into `trial/blind_boost/` in that checkout. Tested with Python dependencies scikit-learn 1.8.0, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0. The cached bank `results/st2-visual-ablation/openclip_embeddings.npz` (1658 identities) has SHA256 `4d42f87d2d466adf9494b9021235dfb11537004af81ec29076ffc5264bc02186`. CV comparison additionally requires the existing Dec15 OOF files and Dec16 calibration helpers in that revision; prediction does not.

```sh
mkdir -p trial/blind_boost
export PYTHONPATH=.:research/st2/experiments/2026-12-16/oof-calibration
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python trial/blind_boost/blind_boost.py cv
python trial/blind_boost/blind_boost.py predict --arm multimodal
python trial/blind_boost/blind_boost.py evaluate
```

Fresh prediction was repeated: all 2,320 CSV rows matched exactly. ZIP metadata timestamps can vary. The separate input-only `predict --arm panel --phase <released CSV> --output <ZIP>` path also passed a synthetic unseen-painting schema check with a nonexistent visual bank, producing 20 triples and no hidden labels as input. It is an executable lower-performing control, not the incumbent. The multimodal arm needs compatible image and concept features for new paintings (not present in the archived bank); it fails explicitly on missing embedding coverage. The exact original rank-8 DINO / SigLIP / OpenCLIP / title-encoder upstream chain has not been regenerated; the incumbent's archived-Development-input replay alone does not demonstrate blind Evaluation readiness. The experiment does not claim parity with that chain.

Only source and aggregate metrics are included here.
