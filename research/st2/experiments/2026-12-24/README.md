# ST2: conditional binomial latent factors

We fit a two-factor logistic-normal model to the eligible Train painting/language counts. A shared painting latent variable has a standard bivariate normal prior; language-specific intercepts and factor loadings give its binomial logit. Missing painting/language combinations contribute no likelihood. A visual variant also adds Train-fitted 16-component OpenCLIP PCA, with global and language-specific penalized slopes. Both models optimize the marginal binomial likelihood using a fixed 9-by-9 Gauss-Hermite quadrature and analytic gradients. At inference, the revealed panel alone updates posterior quadrature weights; source counts are approximated by the median count per language in the fitting set. Target probabilities are posterior averages. This assumes ignorable missingness conditional on the model and approximates count precision when a source count is unavailable. The visual variant is compared with the same latent model without visual features.

The predetermined blend is 20% visual latent posterior and 80% conditional incumbent. All three painting-disjoint Train folds improve (-0.000471, -0.001394, -0.000250 bits), and all three fitting optimizations converge. The nonvisual blend worsens every fold. After locking the candidate, its exact Development ZIP scores 0.691214 vs 0.687739 for the incumbent (paired change +0.003475; fixed-weight painting bootstrap 95% interval [+0.000815, +0.006448]; six of 21 target languages improve). The candidate is rejected. The incumbent remains unchanged. These local scores are not Codabench submissions. The archived upstream OOF forecasts were reused; the entire upstream pipeline was not refitted in each outer fold.

## Reproduction

Use the working directory and module path from the [incumbent replay](https://github.com/alimisara/artemotion-28/tree/main/research/st2/experiments/2026-12-16/oof-calibration). The feature bank is on main at `results/st2-visual-ablation/openclip_embeddings.npz`, SHA-256 `4d42f87d2d466adf9494b9021235dfb11537004af81ec29076ffc5264bc02186`. The script defaults to Train only. The optional Development flag scores the locked candidate only after the all-fold convergence-and-improvement gate passes.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python /path/to/latent_votes.py \
  --bank /path/to/results/st2-visual-ablation/openclip_embeddings.npz --development
python /path/to/latent_paired.py --reference adaptive_run/ST2_Adaptive.zip \
  --candidate ST2_Latent_Votes.zip
```

The independently read archives are validated against the 2,320 official triples, 83 paintings and 21 target languages. Only code and aggregate results are stored here.
