# ST2 DINOv2 encoder regeneration and independent inference (1 January)

## Frozen image encoder and adapter input recovery

A local CPU installation (PyTorch 2.5.1+cpu) and the official DINOv2 ViT-S/14 weights were used to re-encode all 1,658 available artwork images at 168 x 168. This reproduces the archived preprocessing: bicubic letterbox with RGB (124, 116, 104), ImageNet normalization, normalized 384-dimensional CLS and patch-mean vectors. The source revision and official checkpoint SHA256 are in the script and manifest. A four-image batch-order/single-image test returned zero maximum difference. A separate single-image bank of a synthetic unseen identity was generated and passed the 20-triple prediction ZIP schema check.

Additionally, the archived final-block Q/K/V caching script at 126 x 126 ran on 1,654 eligible Train and Development painting identities. On twelve evenly spaced paintings, reconstructing the frozen final CLS token from the cached half-precision keys/values agreed with the official model (max absolute error .00452274, minimum cosine similarity .99999976). All cached final-block parameters matched the loaded official model. This verifies the numerical representation needed by the historical rank-8 adapter; it does not establish identity with an unavailable historical cache or reproduce the original trained adapter predictions. The SigLIP/OpenCLIP/title features and full historical calibration chain still require separate provenance checks.

## Independent model

The fresh DINO-only grouped-binomial predictor uses the same revealed-panel and language-prior features as its matched panel-only control. Each DINO view is whitened to 16 PCA components using only the fitting paintings. The augmented model uses 32 components, panel interaction and the same fixed L2=.015, training masks (8, seed139), held-out masks (4, seed815) and macro weights. No archived predictions are inputs to the standalone model.

| Train fold | Incumbent | Panel | Panel + DINO | .20 blend | .20 DINO minus panel offset |
|---|---:|---:|---:|---:|---:|
| 0 | .6062500 | .6392499 | .6372405 | .6087173 | .6062816 |
| 1 | .6971942 | .7274635 | .7261510 | .6990959 | .6973473 |
| 2 | .6333814 | .6597397 | .6576898 | .6342085 | .6336108 |
| Mean | .6456085 | .6754844 | .6736938 | .6473405 | .6457466 |

The DINO arm beats the matched independent panel control in each Train fold, so the standalone arm was locked for the inference preflight. No blend or offset passed the all-fold promotion gate. The independently generated Development ZIP has 2,320 triples, 83 paintings and 21 target languages; log loss .7291267989, JSD .0585284590 and shift correlation .7048144964. Exact CSV replay and separate Train metric replay passed. This weak but executable standalone fallback is not promoted: incumbent local Development stays .6877389003. No Development selection, platform submission or leaderboard change is claimed.

## Reproduce

Use repository revision `f6ddd35e84c4988f82daca018b99f312e3b5575a` for images, Train tables, phase helpers and archived calibration/OOF comparison inputs. If using sparse checkout, run `git sparse-checkout add images`. Use the indicated local paths for scripts from this experiment and the December 30 experiment. The Q/K/V cache script is already in the historical archive.

```bash
mkdir -p trial/encoder_probe/checkpoints trial/beta_binomial
# Copy encode_dino_cpu.py, dino_binomial.py and check_qkv.py to trial/encoder_probe/
# Copy ../2026-12-30/beta_binomial.py to trial/beta_binomial/
python -m pip install --target trial/encoder_probe/deps --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple 'torch==2.5.1+cpu'
# numpy, scipy, pandas, Pillow, scikit-learn are also required.
git clone https://github.com/facebookresearch/dinov2.git trial/encoder_probe/checkpoints/code
git -C trial/encoder_probe/checkpoints/code checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth -o trial/encoder_probe/checkpoints/dino.pth
export OPENBLAS_NUM_THREADS=1
PYTHONPATH=trial/encoder_probe/deps:. OMP_NUM_THREADS=6 python trial/encoder_probe/encode_dino_cpu.py --source trial/encoder_probe/checkpoints/code --checkpoint trial/encoder_probe/checkpoints/dino.pth --out trial/encoder_probe/dino
export PYTHONPATH=.:research/st2/experiments/2026-12-16/oof-calibration OMP_NUM_THREADS=1
python trial/encoder_probe/dino_binomial.py cv
python trial/encoder_probe/dino_binomial.py predict
python trial/encoder_probe/dino_binomial.py evaluate
# For a new phase, extract its image folder to a separate bank with encode_dino_cpu.py.
# Then predict with --query-bank NEW_BANK.npz --phase OFFICIAL_PHASE.csv --output OUTPUT.zip.
```

Historical 126-pixel adapter cache validation:

```bash
mkdir -p trial/encoder_probe/qkv/checkpoints/dinov2
cd trial/encoder_probe/qkv
ln -s ../../.. repo
ln -s ../../../checkpoints/dino.pth checkpoints/dinov2/dino.pth
ln -s ../../../checkpoints/code checkpoints/dinov2/code
PYTHONPATH=../deps:repo OMP_NUM_THREADS=5 python repo/research/st2/experiments/2026-12-15/archived-sources/st2_dino_qkv_cache.py
cd ../../..
PYTHONPATH=trial/encoder_probe/deps:. OMP_NUM_THREADS=5 python trial/encoder_probe/check_qkv.py --source trial/encoder_probe/checkpoints/code --checkpoint trial/encoder_probe/checkpoints/dino.pth --cache trial/encoder_probe/qkv/st2_dino_qkv_cache.npz --last-block trial/encoder_probe/qkv/st2_dino_last_block.npz --out trial/encoder_probe/qkv_metrics.json
```

All generated features, weights, predictions and images are local dependencies; only source, documentation and aggregate metrics are published.
