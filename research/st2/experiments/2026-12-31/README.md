# ST2 spatial image descriptors (31 December)

A matched grouped-binomial model isolates information from image pixels that might be compressed away by semantic encoders. 1,658 image files were recovered from the existing repository tree and decoded successfully. Each image is resized to 96 x 96 after correcting orientation. The 409-dimensional deterministic descriptor consists of aspect ratio, global and 3 x 3 spatial color statistics, hue and luminance histograms, multi-scale spatial gradient orientation and magnitude, local binary patterns, high-frequency residual energies, and radial spectral power. No painting labels, title text, style folder names, image embeddings learned on Development or external images are used to produce these descriptors.

The matched control is the grouped-binomial arm from 30 December: target-language priors, revealed language panel, 16 OpenCLIP PCA components, 27 concept scores, interactions. The image arm adds 16 whitened PCA components of the pixel descriptors and their interactions with the revealed-panel average. Pixel standardization and PCA are fit exclusively on each outer fitting fold. Both independent models use the same training masks, labels, macro weights and L2 penalty (.015). Eight fitting masks (seed 139), four fixed holdout masks (seed 815), and three painting-disjoint official Train folds. Two fixed combinations of the image arm with the historical incumbent are a .20 probability blend and a .20 image-minus-control logit offset. Promotion requires improvement on every fold and the matched-control criterion.

| Train fold | Incumbent | Matched control | Image descriptors | .20 image blend | .20 image offset |
|---|---:|---:|---:|---:|---:|
| 0 | .6062500 | .6321555 | .6323780 | .6080802 | .6062940 |
| 1 | .6971942 | .7227517 | .7218328 | .6982942 | .6970577 |
| 2 | .6333814 | .6540901 | .6532704 | .6332397 | .6332089 |
| Mean | .6456085 | .6696658 | .6691604 | .6465380 | .6455202 |

The independently fitted image model improves on the matched control in two folds but worsens the first. The image-offset diagnostic has a small average improvement, but fails on fold 0. Neither candidate passes the Train promotion gate. No Development candidate labels were scored; reference Development remains .6877389003. The restored images are useful for a future audit of the frozen encoder chain, but the new descriptors are not equivalent to those encoders and do not establish test readiness.

## Reproduce

Use revision `f6ddd35e84c4988f82daca018b99f312e3b5575a` for the existing tables, phase helpers, image tree, archived OOF and calibration utilities. If using a sparse checkout, run `git sparse-checkout add images` in that checkout to obtain all 1,658 images. The original OpenCLIP bank at `results/st2-visual-ablation/openclip_embeddings.npz` has SHA256 `4d42f87d2d466adf9494b9021235dfb11537004af81ec29076ffc5264bc02186`. Copy the scripts from this directory and the 30 December experiment to the indicated local paths; install numpy, pandas, scipy, Pillow and scikit-learn.

```sh
mkdir -p trial/spatial_pixels trial/beta_binomial
# Copy spatial_pixels.py to trial/spatial_pixels/
# Copy ../2026-12-30/beta_binomial.py to trial/beta_binomial/
export PYTHONPATH=.:research/st2/experiments/2026-12-16/oof-calibration
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python trial/spatial_pixels/spatial_pixels.py extract
python trial/spatial_pixels/spatial_pixels.py cv
```

Only aggregate metrics, source and documentation are distributed here. The extracted per-painting descriptor bank remains local.
