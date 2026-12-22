# ST2: masked multimodal emotion-supervision comparison

The experiment recovers the OpenCLIP embedding bank archived on main and compares two weighted softmax heads: one learns positive/negative labels exactly, and the other learns all eight original emotion probabilities, summing the four positive classes at inference. Both use the identical PCA visual features, target-language indicators, source-language masks and revealed positive shares, with low-dimensional visual interactions. All visual projections, class priors and coefficients are fitted on other paintings. The four archived reveal masks and official-style source/target weights are reused in the three painting-disjoint folds. For each target, original Train emotion counts are reconciled exactly against the binary counts before fitting.

With fixed ridge 0.04, the eight-class head was worse than its matched binary control on every fold. A pre-specified 15% blend into the conditional incumbent had Train loss deltas +0.002038, +0.000668 and −0.000465; the matched binary blend also failed the all-fold gate. No candidate passed and no Development labels were scored. The incumbent was retained. This distinguishes richer training supervision from additional inputs: inference uses only binary revealed votes and image embeddings.

Use the incumbent calibration working directory and module path described in [its replay instructions](https://github.com/alimisara/artemotion-28/tree/main/research/st2/experiments/2026-12-16/oof-calibration). The bank is `results/st2-visual-ablation/openclip_embeddings.npz` in the same main checkout; the annotation file is the authorized Train/Development CSV, filtered to Train before extracting label counts.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python /path/to/emotion_multitask.py \
  --bank /path/to/results/st2-visual-ablation/openclip_embeddings.npz \
  --annotations /path/to/annotations/artelingo28_train_val.csv
```

Feature-bank provenance: main commit `f6ddd35e84c4988f82daca018b99f312e3b5575a`; SHA-256 `4d42f87d2d466adf9494b9021235dfb11537004af81ec29076ffc5264bc02186`.
