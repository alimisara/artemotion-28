# ArtEmotion-28 Swahili progress report

Prepared 7 December 2026 for the 10 December academic presentation.

**ST2 is the clearest result.** On the same Development triples, the model selected on training folds reduced Swahili log loss from **0.8489 to 0.7794 bits**. ST1's CPU fusion added 0.0034 Swahili macro-F1 and failed the paired image check. ST3's CPU visual controls increased Swahili log loss relative to the language prior. Pretrained AfroXLMR, SigLIP 2 and CLIP experiments are ready to run in Colab, with task-level results pending actual checkpoint loading and GPU execution.

## Dataset and protocol

| Swahili support | Train | Development |
|---|---:|---:|
| Raw captions | 6,947 | 372 |
| Scored emotion captions | 6,942 | 372 |
| Paintings with scored captions | 1,520 | 80 |
| Eligible sentiment painting–language groups | 993 | 55 |
| Positive votes among all mappable votes | 61.70% | 60.22% |
| Positive votes within eligible groups | 61.07% | 58.55% |
| Eligible groups with mixed votes | 66.57% | 69.09% |

The exact language ID is `Swahili`. Each eligible Swahili group has five mappable votes. Contentment is the most frequent training class with 2,027 captions (29.20%) and anger the least frequent with 190 (2.74%). ST1's 744 Swahili phase rows include the 372 decoys. ST2's 147 Swahili target triples represent only 28 paintings and 20 source partners, with 19 partners on at least three paintings. ST3 has 55 Swahili pairs among 849 multilingual Development rows. [EDA notebook](../notebooks/swahili_eda.ipynb) · [Presentation figure](figures/swahili_eda.png)

The organizers allow a language focus within each subtask. ST1 ranks multilingual submissions by per-language macro-F1, with at least 50 test captions for a language to count. ST2 requires at least five eligible source partners on at least three Evaluation paintings. ST3’s primary metric couples multiple languages within each painting. Its secondary language log-loss aggregate uses a 20-pair minimum. Swahili clears the analogous support checks on released Development data. Confirm its exact Evaluation membership and support when phase inputs are released. Our pipelines cover the full released input keys, including ST1 decoys and the other languages needed by the ST3 ranking metric. [Official evaluation and participation rules](https://github.com/artemotion-28/artemotion-28#evaluation)

All measured models fit only official training data. Development scores use held-out paintings. ST2 model choice and mask simulation use painting-disjoint folds of train. The ST1 and ST3 CPU runs are fixed-configuration controls. The official reference documentation gives aggregate ST1 and ST3 results without a Swahili breakdown. The Swahili ST2 blend score below comes from rerunning the official estimator and applying the documented hierarchy locally. [Official reference baselines](https://github.com/artemotion-28/artemotion-28#baselines)

## ST1 · Emotion prediction

| Development run | Swahili macro-F1 | Swahili weighted F1 | Swahili accuracy | All-language macro-F1 |
|---|---:|---:|---:|---:|
| Caption-count Naive Bayes control | 0.4133 | 0.4293 | 0.4624 | 0.3408 |
| Caption counts plus RGB/edge fusion control | 0.4168 | 0.4341 | 0.4651 | 0.3398 |
| Official XLM-R text, organizer reported | — | — | — | 0.550 |
| Official XLM-R + ViT, organizer reported | — | — | — | 0.535 |

One Swahili pair was correct only with the real image and three were correct only with the wrong image (one-sided paired test $p=0.9375$). Across languages the counts were 80 and 73 ($p=0.3139$). Text-only predictions agreed across all real/decoy pairs. The local wrong-image pairs are seeded Development diagnostics. They do not establish official scoreboard eligibility. [Confusion matrices](st1/figures/swahili_cpu_confusions.png) · [ST1 notebook](../notebooks/st1_swahili.ipynb)

The GPU pipeline freezes AfroXLMR and SigLIP 2, trains shared heads on multilingual train and adapts the heads on Swahili train. It models fusion logits as $z_T + g(h_T,h_V)r(h_T,h_V,h_T\odot h_V)$, with a sigmoid gate $g$ and caption–image interactions in $r$. Class-balanced cross-entropy uses inverse-square-root class frequency. The same fitted text head produces deterministic text-only predictions and stays frozen during visual head training. The experiment tests whether the learned visual residual improves macro-F1 and wins paired comparisons on the correct image. The proposed encoders have not been measured in this run.

## ST2 · Predicting Swahili sentiment from revealed languages

| Development estimator | Swahili log loss, bits | All-target log loss, bits |
|---|---:|---:|
| Official single-source blend, locally reproduced | 0.8489 | 0.7954 |
| Adaptive multi-source shrinkage, selected on training folds | **0.7794** | **0.7366** |
| Regularized binomial model | 0.7925 | 0.7310 |
| CatBoost, exploratory Development comparison | 0.7730 | 0.7279 |

The selected estimator uses $q_t=\mathrm{clip}[\pi_t+\frac{m}{m+0.5}\frac{1}{m}\sum_s(p_s-\pi_s)]$, where $m$ is the number of distinct revealed sources, $p_s$ is the released source share, and $\pi_s$ is its training prior. Centering removes that source's marginal positivity. Shrinkage increases when few sources are available. The estimated Swahili change is **−0.0695 bits**, with a 95% paired painting-bootstrap interval **[−0.1351, −0.0103]** over 28 paintings. Under the documented Evaluation support filter applied locally, the Swahili blend and shrinkage scores are 0.8790 and 0.8062. CatBoost scored lower on Development and remains exploratory because it was not the Swahili cross-validation winner. [Development comparison](figures/st2_development_comparison.png) · [ST2 notebook](../notebooks/st2_swahili.ipynb)

Removing Vietnamese increased Swahili loss by 0.0247 bits on 14 affected paintings. Removing Yoruba increased it by 0.0213 on 15 paintings, and removing Indonesian reduced it by 0.0560 on six. These are descriptive, conditional effects on different painting subsets. They support testing source reliability with regularization and more paintings. [Source-drop sensitivity](figures/st2_swahili_source_ablation.png)

## ST3 · Image-based sentiment

| Development run | Multilingual within-painting contrast | Multilingual log loss, bits | Swahili log loss, bits | Swahili group Brier | Swahili MAE | Swahili across-painting Pearson |
|---|---:|---:|---:|---:|---:|---:|
| Language prior | 0.3644 | 0.8678 | **0.9807** | **0.1022** | **0.2636** | undefined |
| RGB/edge descriptors + logistic head | 0.3174 | 0.8631 | 0.9906 | 0.1056 | 0.2662 | 0.0743 |
| RGB/edge descriptors + residual head | 0.3695 | 0.8960 | 1.0187 | 0.1155 | 0.2768 | 0.0913 |
| Official CLIP logistic, organizer reported | **0.448** | **0.750** | — | — | — | — |

Swahili mean calibration gaps (prediction minus observed share) were **+0.0252**, **+0.0272**, and **+0.0229** for the prior, pixel logistic, and pixel residual, respectively. The prior gives a constant Swahili probability, so that row's across-painting correlation is undefined. That single-language diagnostic is distinct from the ranking metric. The residual increased multilingual contrast by 0.0051 over the prior (paired painting-bootstrap 95% interval [−0.0246, +0.0340]). Swahili log loss increased by 0.0380 bits (interval [−0.0406, +0.1188]). Vote-level Brier scores were 0.2433, 0.2467, and 0.2566 for the prior, pixel logistic, and pixel residual. [Swahili calibration](figures/st3_swahili_calibration.png) · [ST3 notebook](../notebooks/st3_swahili.ipynb)

The GPU comparison uses frozen SigLIP 2 with a small residual MLP and a language-specific interaction. Its logit has a language intercept, a shared visual effect and a language-specific visual adjustment. Training uses binomial loss on positive and negative vote counts. The comparator uses the official-style CLIP logistic design with language intercepts and image–language interactions. The measured RGB/edge runs use inexpensive image descriptors and cannot establish how either pretrained encoder performs.

## Reproducibility and what remains

Cloud verified Hub metadata for the pinned AfroXLMR base (1.11 GB), SigLIP 2 base (1.50 GB) and CLIP ViT-B/32 (0.61 GB) weight files. The actual weight URLs redirected to `us.aws.cdn.hf.co`, where the Cloud proxy returned HTTP 403. Tiny CPU vision models verified CLIP and SigLIP 2 projection and cache reuse. A Colab GPU is practical for frozen encoding of the full caption/image sets, especially ST1, and a one-image/one-caption probe should precede the full job. ST2 runs on CPU. The Colab notebooks persist outputs to Drive and ST1/ST3 reuse the same pinned SigLIP 2 cache. [Shared setup notebook](../notebooks/colab_setup.ipynb)

The CPU runs saved configuration manifests, metrics, per-row predictions, and validated Development ZIPs in the Cloud workspace. Commands and export locations are documented in each task directory. For the presentation, lead with the paired ST2 result and describe ST1 and ST3 as measured controls with neural comparisons pending.
