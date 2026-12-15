# Historical ST2 sources, December 12–15

This archive preserves earlier experiment code and **aggregate** results.
It includes visual retrieval, multi-source masking and attention, DINOv2
adapter and spatial features, calibration, panel covariance, alternate
vote likelihoods, text distillation, taxonomic and affective auxiliary
losses, and five separate morning experiments. It is a research archive:
multiple reference models and split conventions were tested over time.
Compare each variant with its own recorded comparator, not with the lowest
number in this folder. Some scripts depend on locally generated
predictions/OOF, image feature banks, optional third-party checkpoints, or
historical models not distributed in this commit. These are preserved
experiments, not all rerunnable from a fresh checkout without rebuilding
those prerequisites.

## Local setup

Use a separate writable working directory. Copy the necessary script(s)
and the adjacent source dependencies from this archive to it. Provide a
research checkout of `alimisara/artemotion-28` (`research/st2-multilingual`)
at relative path `repo/`, with the official public annotations, phase inputs,
and earlier research folds. Expose its `research` package with
`PYTHONPATH=.:repo`. For a morning script also preserve the
`art_20261215/st2/` path in the working directory (copy the source from
`morning/` into it before executing). Refer to the script's file reads for
the exact local prediction and feature-cache prerequisites. Optional
checkpoint preparation scripts use `checkpoints/dinov2`,
`checkpoints/openclip`, and `checkpoints/clip` or the documented local
environment variables. These replace old temporary locations and do not
download or upload files automatically. Torch-dependent scripts require
a local CPU or GPU PyTorch and optional encoders have their own dependencies.

Result JSON files under `metrics/` contain only aggregate scores and
uncertainty summaries. No source annotations, caches, row-level predictions,
individual fold assignments or ZIP submissions are added here. The newer
working experiment and the Development-tuned result have separate runners
and reproducibility notes in the enclosing directory.
