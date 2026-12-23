# ST2: Newton tree residual calibration

Twenty-four shallow regression trees estimate successive binomial Newton corrections around the conditional incumbent. Each tree partitions the training residual divided by binomial curvature; leaf updates use the summed gradient divided by summed curvature plus a fixed ridge of 120, multiplied by a learning rate of 0.08. Target/language macro weights are those from the archived painting-disjoint masks. The matched control uses revealed source votes, target identity and panel summaries; the multimodal variant also uses 24 Train-fitted OpenCLIP PCA components and the archived semantic concept similarities. No tree, projection or leaf correction is fitted on validation paintings. The upstream OOF forecasts are reused, so the full upstream pipeline is not nested again.

Both variants improved the first two Train folds but worsened the third. The multimodal loss changes were −0.000577, −0.000147 and +0.001279 bits. This reduced the third-fold deterioration relative to the nonvisual variant (+0.003901) but did not pass the all-fold gate. No Development labels were scored; the incumbent remains unchanged.

Use the existing calibration working directory and module path described in the [incumbent replay](https://github.com/alimisara/artemotion-28/tree/main/research/st2/experiments/2026-12-16/oof-calibration). The feature bank on main is `results/st2-visual-ablation/openclip_embeddings.npz`; SHA-256 `4d42f87d2d466adf9494b9021235dfb11537004af81ec29076ffc5264bc02186`.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python /path/to/residual_boost.py \
  --bank /path/to/results/st2-visual-ablation/openclip_embeddings.npz
```
