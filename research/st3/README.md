# ST3 Swahili research

Use paintings and target languages to predict probabilities for every eligible
Development row. Swahili is the primary diagnostic, alongside the multilingual
scoring protocol required for the task.

From the repository root, run the fixed-seed CPU control with PyTorch installed
and the shared requirements available.

```bash
python -m research.st3.run --encoder pixels --device cpu --out /tmp/artemotion-st3-pixels
```

Open `notebooks/st3_swahili.ipynb` for the frozen SigLIP 2 experiment and the
official-style CLIP logistic comparator. All image path joins use the released
painting key. Phase predictions use multilingual rows in the released order,
and ground-truth counts enter only for Development scoring. The default schedule
uses 18 epochs and a fixed seed of 42. In the notebook, point both ST1 and ST3
at the same Drive visual cache to reuse SigLIP 2 embeddings.

## Model

For painting feature vector $x$ and language $\ell$, the residual model uses
$h(x)=\mathrm{dropout}(\mathrm{GELU}(\mathrm{LN}(Wx+b)))$ and the positive
probability $q=\sigma(\alpha_\ell+w^\top h(x)+e_\ell^\top h(x)/\sqrt{d})$.
The language intercept starts at the logit of the training vote-pooled prior.
The language vector starts at zero. Shared image effects can transfer across
languages, while the image–language residual can adapt to Swahili. On the same
multilingual training rows, compare the default equal language weights with a
separately recorded `--swahili-weight 2` adaptation run if Swahili diagnostics
justify it. The loss on vote counts is proportional to
$-k\log q-(n-k)\log(1-q)$. The fit uses AdamW and dropout. Only training
paintings set the feature standardization. The frozen encoder never sees labels.

The logistic comparator uses shared visual weights, a language intercept and a
language-specific interaction block, matching the organizer's logistic design
with $C=0.3$. For the pixel experiment, both visual heads use mean and standard
deviation of RGB channels, eight-bin color histograms, coarse spatial luminance
and luminance gradients. Model choices and fixed epoch count require further
validation on grouped training folds before treating Development differences as
robust.

## Outputs

Each run saves the manifest, metrics, flat comparison table, model checkpoints,
prediction CSVs, validated submission archives and Swahili calibration plot.
Swahili log loss is reported in bits and averaged across its painting groups.
Group Brier is mean squared error against the observed positive share.
Vote Brier is computed against binary votes, averaged within groups and then
across groups. Calibration bins span equal probability intervals. A positive
calibration gap means overprediction of positivity. Across-painting Pearson is
undefined for constant predictions. It is distinct from the official-style
within-painting cross-language contrast.

The organizers report Development contrast 0.448 and log loss 0.750 bits
for CLIP with language-specific weights. No organizer Swahili-only metrics were
found in the released baseline documentation. The CLIP and SigLIP 2 weight
CDN was blocked in Codex Cloud. The local pixel experiment gives measured
CPU controls while both pretrained experiments await loading and execution in Colab.

## Latest multilingual Development work

See [the December ST3 experiment results and reproducible commands](experiments/README.md).
