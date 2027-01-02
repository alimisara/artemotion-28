# ST3 fresh-image CLIP fallback preflight (2 January)

This is a separately labelled fallback, not the selected spatial-calibration
system that scored 0.482905 on Development. It implements the organizer's
CLIP ViT-B/32 language-specific logistic objective (global image embedding,
language one-hot and image-language interactions; C=0.3, eligible groups of
at least five scored votes) using the repository's existing sparse design.
The sparse representation avoids building two dense copies of the
multi-gigabyte design matrix. A direct equality check compares the sparse
and dense feature designs on actual training rows. Train only; all supplied
phase painting IDs and any additional explicit exclusion lists are removed
from fitting. The inference inputs are image files and target language.
The historical SigLIP/OpenCLIP/DINO calibration chain is not used.

The encoder uses the official OpenAI CLIP checkpoint at the pinned model
revision, with local downloads verified by SHA256 before loading. Only
the vision model and projection are instantiated, and embeddings are
cached by image content, model and preprocessing manifest, atomically.
The prediction ZIP is checked with the repository's schema validator.
In test mode the phase is explicitly checked to exclude English, Arabic
and Chinese. No hidden labels are used. On actual Evaluation release,
use the official test CSV and authorized image files, and add every
official Evaluation painting exclusion list with `--extra-exclusion`.

## Reproduce

Use `research/st3` revision `6e70ff8091e2955fe5358e41ddb1a998ae0ceee6`
for existing repository modules, annotations, phase CSV and image tree.
If using sparse checkout, include `research phase_inputs tables annotations images`.
Copy this directory's `clip_fallback.py` into `trial/`.

```sh
mkdir -p trial/models/clip trial/deps
python -m pip install --target trial/deps --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple 'torch==2.5.1+cpu' 'torchvision==0.20.1+cpu' 'transformers==4.49.0'
# Also ensure pandas, scipy and scikit-learn are installed.
for f in config.json preprocessor_config.json pytorch_model.bin; do
  curl -fL "https://huggingface.co/openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/$f" -o "trial/models/clip/$f"
done
export PYTHONPATH=trial/deps:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
python trial/clip_fallback.py --phase dev --model-dir trial/models/clip --cache trial/cache --out trial/dev_clip
python -m research.st3.experiments.validate_development --repo-root . --archive trial/dev_clip/ST3_CLIP_Fallback.zip
# After official release only:
# python trial/clip_fallback.py --phase test --model-dir trial/models/clip --cache trial/cache --out trial/eval_clip --extra-exclusion OFFICIAL_EXCLUSION.csv
```

The local result is not a platform submission. No generated predictions,
image files, checkpoints, cached embeddings or weights are published here.

## Measured preflight

On 2 January, the clean CPU run encoded 1,656 images, fitted 16,019
eligible Train groups across 1,571 paintings and wrote all 849 Development
pairs (85 paintings, 82 eligible for the contrast metric). The independent
repository validator measured **0.4494273766 cultural contrast** and
**0.7502724504 bits log loss**. This is close to but not asserted to be
exactly the organizer's published 0.448/0.750 reference; the sparse solver
and software versions are pinned here. Clean run elapsed 99.63 seconds
after model download, with peak process RSS 1,488.9 MiB. A second complete
fit on the cached image vectors reproduced the prediction CSV byte for byte
(9.54 seconds, 1,048.0 MiB). A synthetic unseen painting ID and a distinct
mirrored image, with nine valid target-language rows, forced a new image
encoding in test mode and passed ZIP validation. This verifies the
fallback interface, not official Evaluation scores or the ranked model.
