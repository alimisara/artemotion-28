# Multilingual Cross-Cultural Sentiment Prediction through Multi-Source Learning

*A Comparative Study of Statistical and Machine Learning Approaches, with a Swahili Case Study*

**Alimi Sara Gankou**

Can several revealed sentiment shares improve forecasts for a hidden target language? The primary selection criterion is multilingual hierarchical loss on painting-disjoint training folds. Swahili is a secondary case study. All previously fitted candidates also used multilingual training data.

| Result | Verified value |
| --- | --- |
| Multilingual Train CV selection | Binomial logistic, 0.669894 bits averaged over three folds. Second-ranked CatBoost, 0.679732 bits |
| Historical Swahili Train CV selection | Shrinkage 0.5, 0.757506 bits |
| Multilingual Development | Binomial logistic 0.731006 bits and official blend 0.795384 bits. The selected model improved 19 of 21 observed targets |
| Development descriptive minimum | CatBoost 0.727855 bits. Its paired difference from binomial logistic includes zero |
| Swahili Development | Blend 0.848917, binomial logistic 0.792472, original selected shrinkage 0.779415 and CatBoost 0.773021 bits |
| New submission package | All 2,320 official Development keys populated with original binomial predictions. No model re-fit to select or package it |

## Deliverables

- [Colab notebook](https://colab.research.google.com/github/alimisara/artemotion-28/blob/research/st2-multilingual/notebooks/st2_multilingual_analysis.ipynb) · [Notebook source](../../notebooks/st2_multilingual_analysis.ipynb)
- [French scientific report](../../reports/ST2_Multilingual_Scientific_Report_FR.pdf) · [LaTeX](../../reports/ST2_Multilingual_Scientific_Report_FR.tex)
- [English slides](../../presentation/ST2_Multilingual_Oral_Exam.pptx) · [PDF](../../presentation/ST2_Multilingual_Oral_Exam.pdf) · [Timed script](../../presentation/ST2_Oral_Script_EN.md)
- [French oral preparation and examiner questions](../../reports/ST2_Exam_Preparation_FR.pdf)
- [Vector and PNG figures](../../figures/multilingual) · [Underlying tables](../../tables/multilingual) · [Validated ZIP and selection manifest](../../results/st2-multilingual-selection)

## Reproduce in Colab

Open the notebook, choose a CPU runtime and run the first cell. Grant Drive access when requested. Use **Runtime → Run all**. The notebook checks the recorded input hashes and compares metrics against public Development gold. It reads from the original run folders when complete copies are available. It also works with the verified snapshots tracked in this branch. Files are persisted below `/content/drive/MyDrive/ArtEmotion-28/st2-multilingual-analysis/`. The notebook validates ST3 scores from recorded predictions without loading a GPU checkpoint.

Specify `ORIGINAL_ST2_DIR` and `ORIGINAL_ST3_DIR` as environment variables for alternate archive paths. Set `ARTEMOTION_REFIT_ABLATION=1` to reproduce the omission intervention by fitting the unchanged heads once on Train. For the bundled run the notebook defaults to reusing the matched omission replay and regenerating summaries and figures. If the selected archive differs from the bundled scores it refits automatically. No hidden Evaluation gold is accessed.

## Reproduce from the command line

From the project root, install `research/requirements.txt` and `catboost==1.2.8` in a Python 3.12 environment. Use a separate output directory.

```bash
python -m pip install -r research/requirements.txt catboost==1.2.8
python -m research.st2_multilingual.selection --out multilingual-output/results/st2-multilingual-selection
python -m research.st2_multilingual.dataset --out multilingual-output
python -m research.st2_multilingual.evaluation --out multilingual-output --reuse-omissions tables/multilingual
python -m research.st2_multilingual.cases --out multilingual-output
python -m research.st2_multilingual.st3_reference --out multilingual-output
python -m unittest discover -s research/st2
python -m unittest discover -s research/st2_multilingual
```

Remove the `--reuse-omissions` argument to reproduce the inference-time counterfactuals with a Train-only refit. Its full-input predictions match the two unchanged candidates exactly up to floating-point precision and match archived binomial logistic within 5.46 × 10⁻⁶. Both sides of each learned-model omission contrast come from the same re-fit. The new model selection and Development package use the original archived predictions.

To make a fresh candidate run with configurable Train CV, use the [ST2 command-line guide](../st2/README.md). The default is `--selection-scope multilingual` and `--selection-scope Swahili` reproduces the historical criterion. A different exact supported target name is also accepted.

Compile the report from the checkout so that its relative figure and artwork paths resolve. The build uses XeLaTeX with `xurl`, Liberation Serif, Liberation Sans, DejaVu Sans Mono, Noto Sans Tamil and Noto Sans CJK KR. Open the figure and table paths listed in its captions to inspect the underlying numbers.

```bash
cd reports
xelatex -halt-on-error ST2_Multilingual_Scientific_Report_FR.tex
xelatex -halt-on-error ST2_Multilingual_Scientific_Report_FR.tex
```

## Evidence and limitations

| Evidence | Provenance |
| --- | --- |
| Dataset and masks | [Released annotations and phase inputs](https://github.com/artemotion-28/artemotion-28), original simulation code and [dataset output index](../../tables/multilingual/dataset_figure_index.csv) |
| Selection and Development | [Original ST2 run](../../results/original-st2) · [Verified selection and exported predictions](../../results/st2-multilingual-selection) · [All language results](../../tables/multilingual/language_results.csv) |
| Bootstrap and centering | [Paired painting intervals](../../tables/multilingual/bootstrap.csv) · [Same-shrinkage centering diagnostic](../../tables/multilingual/shrinkage_centering_comparison.csv) · [Archived multi-seed ranks](../../tables/multilingual/seed_sensitivity.csv) |
| Matched source omission | [Pair summaries](../../tables/multilingual/source_omission_pairs.csv) · [All paired painting forecasts](../../tables/multilingual/source_omission_paintings.csv) · [Refit provenance](../../tables/multilingual/source_omission_provenance.json) |
| Cases | [Selection and archive forecasts](../../tables/multilingual/cases_summary.csv) · [Source votes and priors](../../tables/multilingual/cases_sources.csv) · [Original captions](../../tables/multilingual/cases_captions.csv) · [Matched omissions](../../tables/multilingual/cases_source_omissions.csv) |
| ST3 | [Three original verified SigLIP 2 result sets](../../results/original-st3) · [Independent local score readback and published CLIP reference](../../tables/multilingual/st3_verified_comparison.csv) |

The paired bootstrap conditions on the recorded fits and Development masks. Sparse source–target cells have restricted coverage. Omitting a source measures a conditional prediction change for a fixed subset. The reports use the dataset's exact image paths and credit WikiArt. The annotation licence excludes the images.

The separate original official-baseline Drive folder and participant Codabench records remain unverified. The published official blend was reproduced independently and the [team-reported platform values](../../tables/team_reported_codabench_vs_local.csv) agree with the local rounding. The historical ZIPs and the new validated Development package establish file validity. They do not establish a server upload. The Evaluation support emulation evaluates the released Development data with stricter support thresholds. It does not use, or estimate a score for, the held-out Evaluation submissions.
