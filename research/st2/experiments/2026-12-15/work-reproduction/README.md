# Independent ST2 Train-CV implementation and vote fusion

These are two separate, independently implemented ChatGPT Work research runs,
not a continuation of the DINO source-panel experiments. The local
Development scores reported by the two runs were **0.7250287906** (CV) and
**0.7172933481** (fusion). Neither improved the Train-selected DINO reference
**0.6921529263**. They were not promoted or submitted. The internal five-fold
Train scores correspond to a different mask and support protocol and must not
be compared numerically with the other experiments' Train scores.

Original source and small aggregate outputs are preserved. The row-level
`cv_run/folds.csv`, out-of-fold caches and prediction ZIPs are intentionally
omitted. The CV command regenerates fold assignments locally.

## Reproduce locally

Use a separate checkout of this project at the research source revision
`035f0941657f428b7e19bc744e2cab86c646e2b8`. Copy the six Python source files
here into the checkout root, and copy the tracked `cv_run` and `panel_run`
configuration/aggregate files to the corresponding local folders. Do not
commit generated predictions or OOF artifacts. The required OpenCLIP
embedding file already belongs to that research revision; it is not duplicated
here. Use Python 3.12 and the package versions in
[README_CV.md](README_CV.md) / [README_Fusion.md](README_Fusion.md).

- CV runner: `python cv_st2.py cv` invokes `cv()`, `select()`, and
  `calibration_cv()`, in order. For the selected configuration, use
  `python cv_st2.py predict` and then `python cv_st2.py evaluate`.
- Fusion runners: follow [README_Fusion.md](README_Fusion.md);
  `python final_cv.py cv` invokes `stability()`. The frozen train-only
  configuration is in `panel_run/locked.json`.
- These local commands never send a submission to Codabench.
