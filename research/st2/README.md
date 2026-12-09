# ST2 multilingual experiments

Run the lightweight Development comparison from the repository root.

```bash
python -m pip install -r research/requirements.txt
python -m pip install catboost==1.2.8
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -B -m research.st2.run --out /tmp/artemotion-st2 --catboost
python -B -m unittest research.st2.test_model
```

Omit `--catboost` for a scikit-learn-only run. Use `--selection-scope Swahili` to reproduce the historical selection criterion, or pass another exact target-language name. Candidate fitting remains multilingual for every scope. The [multilingual Colab notebook](../../notebooks/st2_multilingual_analysis.ipynb) can persist outputs and figures to Drive. `--phase test` uses released Evaluation inputs when available and exports their archive without calculating unknown gold scores. The pipelines predict every triple and include every permitted revealed source in their painting-level features.

To reproduce the revised selection and export the Development ZIP from the original fit artifacts, run:

```bash
python -m research.st2_multilingual.selection --out /tmp/artemotion-st2-selection
```

The verification command uses the original archived Train CV and estimates no parameters. It checks the archived prediction keys and probabilities, the public Development gold alignment and the input data hashes. The reported global version selects binomial logistic from Train CV. CatBoost has the lowest observed Development score and the historical Swahili CV criterion selects Shrinkage 0.5.

## Methods

Let `p_s` be the revealed positive share for source language `s`, `pi_s` its eligible training votes' pooled positive share, and `m` the number of distinct revealed source languages. The organizer's blend is `w * p_s + (1 - w) * pi_t`, with `w` tuned over the organizer's grid on the fitting paintings.

The adaptive shrinkage estimator uses `q_t = clip(pi_t + (m / (m + lambda)) * mean_s(p_s - pi_s), .01, .99)`. Source centering adjusts for different cohort base rates. The zero-centered target prior has more influence with few reveals. The binomial logistic model uses target identity and its interaction with the centered mean, source-specific revealed deviations and presence flags, reveal size and dispersion. A training target with `k` positive votes out of `n` contributes `k` positive and `n-k` negative logistic sample weight. Its L2 penalty limits sparse-language coefficients. CatBoost uses the same source features with target language categorical and fits 120 depth-four trees against fractional labels `k/n`, weighted by `n`.

Training simulates three masks per painting with floor-half source languages, matching the observed Development reveal size rule. Three painting-disjoint folds inside official Train estimate candidate loss with priors re-estimated on each fitting subset. Primary selection minimizes mean all-target log loss across the three folds, with the official blend as a reference. A language-specific scope instead minimizes its mean source-macro loss and requires support on every fold. Public validation counts enter only after Development predictions are made. The shared Development scorer weights source partners equally within targets, then targets equally. The additional Evaluation support emulation applies the documented support filter. Held-out Evaluation eligibility depends on the released official support.

Outputs include per-model predictions, the selected validated ZIP, a manifest with the selection scope and criterion, input hashes and score tables. When Swahili is supported, the runner also saves a Swahili painting bootstrap and source-drop sensitivity for the selected model. The source-drop table averages once per affected painting. Rare support and differing artwork subsets limit comparisons between source languages.
