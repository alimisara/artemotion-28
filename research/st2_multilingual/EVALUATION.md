# Multilingual ST2 diagnostics

Alimi Sara Gankou

The evaluation module verifies the six archived candidate files and the scored Development table against the public annotation counts and official Development input keys. It reproduces the archive's unrounded hierarchical scores, while allowing up to 0.5 × 10⁻⁶ in the exported probabilities, which have six decimals. The historical archives remain read-only.

From the repository root, using the research requirements and CatBoost 1.2.8:

```sh
python -m research.st2_multilingual.evaluation --root . --out analysis-output/full
python -m research.st2_multilingual.evaluation --root . --out analysis-output/replay \
    --reuse-omissions tables/multilingual
python -m unittest research.st2_multilingual.test_evaluation
```

The first command refits the original learned candidates once on the Train masks for new omission probabilities. The second command reuses the committed omission predictions after checking the exact keys and full probabilities against the chosen archive within the recorded refit tolerance. Either command reproduces the original score comparisons from archived predictions and emits CSV tables, PNG and vector PDF figures, and figure captions. Pass `--archive` to read another complete ST2 snapshot with the same run schema and public Development inputs.

| Output | Estimand |
| --- | --- |
| `global_results.csv`, `language_results.csv` | Average equal-weight painting triples within pair, then equal source partners within target, then equal targets. Report improvement as blend minus candidate. Evaluation-support emulation applies at least three paintings per pair and at least five qualifying sources per target to released Development. Final Evaluation remains a separate phase. |
| `cv_development_plot_data.csv` | Original global losses in each training fold, the arithmetic mean and sample standard deviation across folds, and the corresponding held-out Development loss after fitting to full Train. |
| `bootstrap.csv` | Paired percentile intervals from 2,000 multinomial painting resamples per scope. Keep all triples on each resampled painting together. Each replicate excludes missing source–target pairs and averages only represented targets. Target-specific intervals require at least ten paintings and five partners. The intervals condition on fitted predictions and are exploratory without multiplicity adjustment. |
| `source_omission_paintings.csv`, `source_omission_pairs.csv` | Recompute model features after removing one revealed language. Within each source–target pair, compare the exact same paintings. Positive omitted-minus-full loss denotes that removing the source worsened the result. Intervals use 2,000 conditional painting resamples for pairs with at least five distinct paintings. Unavailable pairs are absent from the table and gray in the matrices. |
| `source_omission_global.csv`, `source_omission_model_agreement.csv` | Average observed paired effects equally over each source's targets. Sources can cover different targets and paintings. Model agreements compare matched pairs and stratify by pair support. |
| `source_omission_provenance.json` | Training-only counterfactual fit, same-fitted-model comparison, numerical archive alignment, and fallback when all sources are removed. |
| `shrinkage_centering_comparison.csv` | Fixed Shrinkage λ comparisons. Hold target prior, shrinkage coefficient and clipping fixed and replace the source-specific prior subtraction with a common pooled prior. Positive gain favors source-specific centering. This is a descriptive Development diagnostic. |
| `multilingual_reveal_count_error.csv`, `swahili_reveal_count_error.csv` | Mean errors by organizer reveal-set size. Give each painting–target equal weight. Distinct painting counts, target-group counts and target-language counts show support changes. Reveal size is associated with painting choice, target mix and source composition. |
| `swahili_painting_predictions.csv`, `swahili_calibration_bins.csv`, `swahili_reliability_summary.csv` | One forecast per Swahili painting. The official blend's probabilities are averaged over partners before applying these diagnostics. The five fixed calibration bins count distinct paintings as integers. These values answer a painting-level question distinct from source-macro evaluation. |
| `swahili_source_geography.csv` | Drop all predominantly sub-Saharan African source languages or all other sources on the same Swahili paintings with both observed sets. Numbers removed and languages differ. The contrast describes model behavior and gives no evidence of intrinsic similarity or causal cultural influence. |
| `seed_sensitivity.csv` | Re-evaluate the training-only selection rank on archived runs at three seeds. Compare the original Swahili and current multilingual objectives on the same three folds per seed. |

The vote log loss uses `[0.01, 0.99]` clipping and base 2. JSD, Brier and MAE use raw submitted probability estimates. By-target and global JSD, vote Brier, group Brier and MAE follow the same hierarchy as log loss here. A vote-Brier score includes variation within an empirical distribution, whereas group Brier uses only the squared error of its aggregate fraction. Shift Pearson is explicitly pooled on the rows retained in each scope. Server aggregation and historical platform records require separate confirmation.

The original baseline and archived estimates are provenance baselines. Refit binomial probabilities differed by at most 5.46 × 10⁻⁶ in the audited runtime. CatBoost and shrinkage matched within floating-point precision. Full and omitted comparisons both use the same refitted estimator and separate labels identify the original score comparisons.
