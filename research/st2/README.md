# ST2 Swahili-targeted experiments

Run the lightweight Development comparison from the repository root.

```bash
python -m pip install -r research/requirements.txt
python -m pip install catboost==1.2.8
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -B -m research.st2.run --out /tmp/artemotion-st2 --catboost
python -B -m unittest research.st2.test_model
```

Omit `--catboost` for a scikit-learn-only run. The [Colab notebook](../../notebooks/st2_swahili.ipynb) runs the same code on CPU and can persist outputs and exploratory figures to Drive. `--phase test` uses released Evaluation inputs when available and exports their archive without calculating unknown gold scores. The pipelines predict every triple and include every permitted revealed source in their painting-level features.

## Methods

Let `p_s` be the revealed positive share for source language `s`, `pi_s` its eligible training votes' pooled positive share, and `m` the number of distinct revealed source languages. The organizer's blend is `w * p_s + (1 - w) * pi_t`, with `w` tuned over the organizer's grid on the fitting paintings.

The adaptive shrinkage estimator uses `q_t = clip(pi_t + (m / (m + lambda)) * mean_s(p_s - pi_s), .01, .99)`. Source centering adjusts for different cohort base rates. The zero-centered target prior has more influence with few reveals. The binomial logistic model uses target identity and its interaction with the centered mean, source-specific revealed deviations and presence flags, reveal size and dispersion. A training target with `k` positive votes out of `n` contributes `k` positive and `n-k` negative logistic sample weight. Its L2 penalty limits sparse-language coefficients. CatBoost uses the same source features with target language categorical and fits 120 depth-four trees against fractional labels `k/n`, weighted by `n`.

Training simulates three masks per painting with floor-half source languages, matching the observed Development reveal size rule. Three painting-disjoint folds inside official train estimate candidate loss. The best improved candidate is chosen by mean Swahili source-macro loss across training folds. The official Development release is used once for the comparison, and validation counts enter only after predictions are made. The shared Development scorer weights source partners equally within targets, then targets equally. The additional Evaluation support emulation applies the documented support filter. Held-out Evaluation eligibility for a specific language depends on its published support.

Outputs include per-model predictions, the selected validated ZIP, configuration and input hashes, cross-validation and Development score tables, paired painting bootstrap for the Swahili loss difference, and a Swahili source-drop sensitivity table. The source-drop table averages once per affected painting and is an exploratory diagnostic. Rare support and differing artwork subsets limit comparisons between source languages.
