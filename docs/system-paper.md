# One system paper for all three subtasks

Working title: **[Team] at SemEval-2027 Task 12: Text, Images, and Revealed Votes for Cross-Cultural Emotion Prediction**

The shared question is: **what does each source of evidence add under the constraints of each subtask?** Use one paper with three method subsections, not three papers or a single ST2 study. The [SemEval submission requirements](https://semeval.github.io/paper-requirements.html) give a five-page review limit for one task regardless of subtasks, excluding acknowledgments, references and appendices. Use the official ACL style when preparing the workshop submission. The December course report and the [tentative February 2027 system-paper deadline](https://semeval.github.io/SemEval2027/) are separate milestones.

## Outline

1. **Introduction and task setup** (about ¾ page). Explain the change in evidence across ST1, ST2 and ST3 in one input/output table. Summarize the question and the main comparative findings, not the rank.
2. **Systems** (about 1½ pages). Use one small diagram with three outputs. ST1: lexical text scores, retrieval of similar Train captions, and a supervised DINOv2 image residual, describing both required runs. ST2: use artwork and revealed source votes to estimate target sentiment, then describe the calibration learned from Train out-of-fold predictions. ST3: use images and target language at inference; distinguish auxiliary Train votes from those inputs and explain the language-specific probability calibration and the small correction based on spatial DINO features.
3. **Experimental protocol** (about ½ page). Give official splits, painting-disjoint selection, language coverage, fixed seeds, external data and pretrained model provenance. Explain the ST1 decoy audit and differences in Development and final Evaluation coverage. Mark missing official results as pending.
4. **Results and ablations** (about 1½ pages). Use one table with three blocks, one per subtask: organizer baseline, our baseline, chosen model, decisive ablation. Separate Development and official Evaluation. ST1: text-only vs aligned images; add the official-pair decoy check separately. ST2: keep the title variant as the calibration input and compare it against global and conditional calibration on the same triples. ST3: compare the language prior, the uncalibrated image model and the calibrated candidate, with contrast as primary and log loss as a secondary metric. Include paired uncertainty and secondary metrics where informative.
5. **Error analysis, limits and conclusion** (about ¾ page). Summarize variation across the scored languages without singling out one language. Include class confusion for ST1, disagreement or coverage for ST2, and the contrast/log-loss trade-off for ST3. Discuss sparse votes, the distinction between language groups and cultures, image rights, and limitations of the repeatedly inspected Development split.

## What to borrow from strong SemEval papers

- [AAdaM, SemEval 2024](https://aclanthology.org/2024.semeval-1.114/) ([Best System Paper](https://semeval.github.io/SemEval2024/awards.html)): use matched comparisons to separate the contribution of each intervention and show language-level variation. Apply this to the ST2 calibration and to reporting variation across scored languages.
- [PALI-NLP, SemEval 2025](https://aclanthology.org/2025.semeval-1.161/) ([award](https://semeval.github.io/SemEval2025/awards.html)): describe the text and visual components independently before comparing them. Apply this to the ST1 text/image ablation and decoy check.
- [PAI, SemEval 2025](https://aclanthology.org/2025.semeval-1.150/): present distinct multilingual emotion tracks with distinct metrics and per-language results. Use one shared protocol section, then one result block per ArtEmotion subtask.

## Development results to carry into the report

| Subtask | Current comparison | What to show |
| --- | --- | --- |
| ST1 | [Lexical neighbors + DINOv2](../research/st1/LEXICAL_NEIGHBORS.md): **0.56634** multimodal macro-F1, **0.56076** text-only | Compare with the **0.56560 / 0.55486** previous model and report the real-vs-decoy check. The paired multimodal improvement interval includes zero. |
| ST2 | [Conditional calibration](../research/st2/experiments/2026-12-16/oof-calibration/README.md#conditional-calibration): **0.68774** local log loss; [0.69175 title model and Train OOF](../research/st2/experiments/2026-12-15/title-offset-06917/README.md) | Separate the Train-fold and Development results. Report that earlier Development analysis motivated the calibration family and that the last paired contrast with 0.68845 is inconclusive. |
| ST3 | [Spatial correction with Train-only calibration](../research/st3/experiments/dec16/ranking/README.md): **0.48290** contrast and **0.76290** log loss | Compare with **0.48182 / 0.76351** without the spatial correction. Distinguish the initial calibration gain from the smaller and inconclusive added spatial gain. |

For the course report, use these as Development results and keep the narrative multilingual. For the workshop paper, add the official Evaluation results after those phases close. See the [full results log](development-results.md).

## Before freezing the manuscript

- Freeze one candidate per subtask and tag the exact code revision. Record model IDs, seeds, fold assignments, input resources, evaluation scripts and submission IDs.
- Keep Development model selection on Train only. For the final Evaluation, exclude every held-out painting from all annotated auxiliary sources using the organizer's complete ST3 painting list; respect task-specific phase dates and input restrictions.
- Record both ST1 runs and their decoy diagnostic. Record ST2 log loss and ST3 cultural contrast using the official evaluation settings. Retain secondary metrics and unrounded scores in experiment files.
- Draw one comparison figure and one small example or language analysis. Do not use Development-tuned or unsubmitted scores as ranking claims.
- Cite the organizer task description when available and credit all datasets and pretrained encoders.
