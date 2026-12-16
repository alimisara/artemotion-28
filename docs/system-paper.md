# One system paper for all three subtasks

Working title: **[Team] at SemEval-2027 Task 12: Text, Images, and Revealed Votes for Cross-Cultural Emotion Prediction**

The shared question is: **what does each source of evidence add under the constraints of each subtask?** Use one paper with three method subsections, not three papers or a single ST2 study. The [SemEval submission requirements](https://semeval.github.io/paper-requirements.html) give a five-page review limit for one task regardless of subtasks, excluding acknowledgments, references and appendices. Use the official ACL style when preparing the workshop submission. The December course report and the [tentative February 2027 system-paper deadline](https://semeval.github.io/SemEval2027/) are separate milestones.

## Outline

1. **Introduction and task setup** (about ¾ page). Explain the change in evidence across ST1, ST2 and ST3 in one input/output table. Summarize the question and the main comparative findings, not the rank.
2. **Systems** (about 1½ pages). Use one small diagram with three outputs. ST1: TF–IDF reference and image residual, covering both submissions. ST2: estimate cross-language sentiment using revealed votes and the artwork; describe the agreement calibration in terms of what enters at inference. ST3: image-to-language sentiment, with the extra Train votes clearly distinguished from inputs available at inference.
3. **Experimental protocol** (about ½ page). Give official splits, painting-disjoint selection, language coverage, fixed seeds, external data and pretrained model provenance. Explain the ST1 decoy audit and differences in Development and final Evaluation coverage. Mark missing official results as pending.
4. **Results and ablations** (about 1½ pages). Use one table with three blocks, one per subtask: organizer baseline, our baseline, chosen model, decisive ablation. Separate Development and official Evaluation. ST1: text vs aligned images vs decoys. ST2: original adapter vs agreement calibration and source-vote controls. ST3: language prior vs image model, with and without auxiliary Train votes. Include paired uncertainty and secondary metrics where informative.
5. **Error analysis, limits and conclusion** (about ¾ page). Summarize variation across the scored languages without singling out one language. Include class confusion for ST1, disagreement or coverage for ST2, and the contrast/log-loss trade-off for ST3. Discuss sparse votes, the distinction between language groups and cultures, image rights, and limitations of the repeatedly inspected Development split.

## What to borrow from strong SemEval papers

- [AAdaM, SemEval 2024](https://aclanthology.org/2024.semeval-1.114/) ([Best System Paper](https://semeval.github.io/SemEval2024/awards.html)): use matched comparisons to separate the contribution of each intervention and show language-level variation. Apply this to the ST2 calibration and to reporting variation across scored languages.
- [PALI-NLP, SemEval 2025](https://aclanthology.org/2025.semeval-1.161/) ([award](https://semeval.github.io/SemEval2025/awards.html)): describe the text and visual components independently before comparing them. Apply this to the ST1 text/image ablation and decoy check.
- [PAI, SemEval 2025](https://aclanthology.org/2025.semeval-1.150/): present distinct multilingual emotion tracks with distinct metrics and per-language results. Use one shared protocol section, then one result block per ArtEmotion subtask.

## Before freezing the manuscript

- Freeze one candidate per task and tag the exact code revision. Record model IDs, seeds, fold assignments, input resources, evaluation scripts and submission IDs.
- Keep Development model selection on Train only. For the final Evaluation, exclude every held-out painting from all annotated auxiliary sources using the organizer's complete ST3 painting list; respect task-specific phase dates and input restrictions.
- Record both ST1 runs and their decoy diagnostic. Record ST2 log loss and ST3 cultural contrast using the official evaluation settings. Retain secondary metrics and unrounded scores in experiment files.
- Draw one comparison figure and one small example or language analysis. Do not use Development-tuned or unsubmitted scores as ranking claims.
- Cite the organizer task description when available and credit all datasets and pretrained encoders.
