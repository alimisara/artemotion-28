# ArtEmotion-28 ST2 scientific investigation and oral examination

This branch studies Swahili as a hidden target for ST2. The models were fitted on multilingual Train data. The main comparison uses public Development, with 2,320 official triples across 83 paintings. Swahili contributes 147 triples, 28 unique target paintings and 20 source partners.

The three training painting folds selected adaptive shrinkage with λ = 0.5. On the archived Development predictions it reduced Swahili loss from 0.848917 to 0.779415 bits. The paired painting-bootstrap interval for the reduction is [0.010289, 0.135086] bits. CatBoost had the lowest Development loss in both scopes, with 0.727855 bits globally and 0.773021 in Swahili. The paired CatBoost–shrinkage interval for Swahili includes zero.

## Deliverables

| Artifact | Location |
| --- | --- |
| Executable investigation | [Notebook](../../notebooks/st2_comprehensive_analysis.ipynb) · [Open in Colab](https://colab.research.google.com/github/alimisara/artemotion-28/blob/research/st2-oral-exam/notebooks/st2_comprehensive_analysis.ipynb) |
| French scientific report | [PDF](../../reports/ST2_Rapport_Scientifique_Complet_FR.pdf) · [LaTeX](../../reports/ST2_Rapport_Scientifique_Complet_FR.tex) · [Source bundle](../../reports/ST2_Rapport_Source.zip) |
| English oral examination | [PowerPoint](../../presentation/ST2_Oral_Exam_Final.pptx) · [PDF](../../presentation/ST2_Oral_Exam_Final.pdf) |
| French oral preparation guide | [PDF](../../reports/Guide_Preparation_Orale_FR.pdf) · [Markdown](../../reports/Guide_Preparation_Orale_FR.md) |
| Generated evidence | [Figures](../../figures) · [Tables](../../tables) · [Run files](../../results) |

## Evidence provenance

| Evidence | Data and calculation | Source |
| --- | --- | --- |
| Annotation and mask counts | Original public Train/validation annotations and official Development input keys. Seed 42, three masks per eligible training painting | [EDA implementation](eda.py), [accounting tables](../../tables) |
| Historical ST2 | Six predictions per official input key, joined to public validation gold. Original source code aaa6d3f | [Drive archive](https://drive.google.com/drive/folders/19fXL_0emmdbXBELu00e7PT-BYmRcNb5N) · [verified snapshot](../../results/original-st2) |
| Fresh ST2 | Independently fitted official blend, shrinkage, binomial logistic and CatBoost on same inputs. Original entry point, seed 42 and pinned stack | [Fresh run](../../results/st2-reproduction) |
| Official blend | Unmodified official estimator on the reproduction branch. Weight 0.55 over 161,668 ordered training pairs. Development local replay 0.795384 bits | [Organizer baseline](https://github.com/artemotion-28/artemotion-28/tree/main/baselines/st2) · [branch rerun](../../results/official-st2-reproduction) |
| Uncertainty and ablation | Cluster bootstrap by painting. Original selected-model inference-time source drop, plus matched diagnostics and fixed logistic design re-fits | [Original ST2 run](../../results/original-st2) · [tables](../../tables) |
| Seed sensitivity | Two new Train-only runs with seeds 17 and 71, then scored on Development | [Manifests and scores](../../results/st2-seeds) |
| Original ST3 | Published run with a frozen SigLIP 2 encoder. Recomputed both metrics and Swahili diagnostics from all original prediction files | [Drive archive](https://drive.google.com/drive/folders/1vD9M8zTXHozk9vh7e_Nzi9-DBI3JKqhq) · [verified snapshot](../../results/original-st3) |
| ST3 local control and organizer reference | Fresh CPU pixel controls. Organizer CLIP reference 0.448 multilingual contrast and 0.750 bits | [Pixel run](../../results/st3-pixel-control) · [organizer baseline](https://github.com/artemotion-28/artemotion-28/tree/main/baselines/st3) |
| Participant platform claims | Team-reported values match local rounding. Participant records require independent platform access | [Comparison table](../../tables/team_reported_codabench_vs_local.csv) · [ST2 Codabench](https://www.codabench.org/competitions/18467/) |

The ST2 replay matches five archived prediction columns and differs slightly in binomial probabilities. The original Swahili binomial loss is 0.792472 bits and the replay yields 0.792471. Original model checkpoints stay in Drive. Independent access to the historical official-baseline Drive folder and participant Codabench records remained unavailable. The final Evaluation results are pending.

## Reproduction checklist

1. Use this branch. Read the run manifest for the implementation commit and input SHA-256 digests. The notebook checks the archived input hashes and the original run’s alignment against phase keys and public gold.
2. Open the notebook in Colab and grant Drive access. Local execution uses the repository snapshots if the original Drive paths are absent. The notebook reads from the supplied archives and writes its own figures and tables to `MyDrive/ArtEmotion-28/st2-comprehensive-analysis/` or to the configured local output directory.
3. For an entirely fresh ST2 replay, install `research/requirements.txt` and `catboost==1.2.8` and run from the repository root:

   ```bash
   python -m research.st2.run --root . --phase dev --seed 42 --catboost --out analysis-output/fresh-st2
   ```

   The optional notebook cells can refit the logistic variants and model-parameter inspections. ST3 pixel controls can run on CPU. A fresh SigLIP 2 fit needs the checkpoint and a suitable runtime. Archived SigLIP 2 scores are independently checkable without a GPU.
4. Compile the report from `reports/` with XeLaTeX twice. Keep the files in `report_assets/` beside the main `.tex` file.
5. Rehearse from the PowerPoint speaker notes and guide. The timed sequence ends with the Questions slide. Backup analysis and the supplied assessment rubric follow it.

The notebook was executed locally with the pinned numerical stack, original ST2/ST3 snapshots and released data. The Colab entry point uses the same analysis cells, with Drive mounting and installation specific to Colab.
