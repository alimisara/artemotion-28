# Multilingual Cross-Cultural Sentiment Prediction through Multi-Source Learning

*A Comparative Study of Statistical and Machine Learning Approaches, with a Swahili Case Study*

**Alimi Sara Gankou**

The timed talk ends at 7:40. The Questions slide and technical backups follow the talk. Transition times are included. The bracketed text describes what to point to and is not spoken.

## 1. Research question (0:00–0:18)

I am Alimi Sara Gankou. My question is whether combining several revealed language groups improves the prediction of sentiment for a hidden target language. I compare statistical and machine learning approaches across languages, then examine Swahili in detail.

## 2. What ST2 predicts (0:18–0:50)

[Point to Crivelli's painting and the source table.]

Four source groups saw the same painting by Carlo Crivelli. Their positive shares range from zero in the Korean annotations to one in the Igbo annotations. ST2 asks for the hidden Swahili share. The logistic model predicts 58.5 percent. When we score it, we find three positive votes out of five, or 60 percent. The picture illustrates where the votes come from. The model receives the revealed shares and language identifiers.

## 3. Language coverage (0:50–1:18)

The raw data contain 28 languages and around 174 thousand annotations. After mapping eight emotions to positive or negative, we require at least five retained votes in a painting-language group. Training has 25 eligible languages. The official Development inputs cover 21 target languages across 83 paintings. Coverage differs by language, so I report the number of paintings and sources alongside each result.

## 4. Training observations (1:18–1:55)

[Trace the three rows for the Morandi painting.]

For each eligible training painting with at least two languages, we create three masks. Each mask reveals roughly half of the eligible groups. Here the same Swahili group is hidden in all three masks. Its target stays at three positive votes out of five, but its predictor variables change with the revealed languages. Across all paintings, this yields 25,125 fitting rows. Expanding across source languages gives 132,690 scoring triplets. All masks of a painting stay in the same fold.

## 5. Baseline and shrinkage (1:55–2:33)

The official blend combines one revealed source share and the target's training prior, with weights 0.55 and 0.45. Shrinkage instead computes each source's deviation from its own training prior. It averages these deviations, pulls the average towards zero, and adds the result to the target prior. The factor is m over m plus lambda. With only a few disclosed sources, the estimate stays closer to the target prior. This gives a simple multi-source reference.

## 6. Binomial logistic and CatBoost (2:33–3:11)

The learned models use the number of sources, their raw and centered shares, dispersion, presence indicators and the target prior. Logistic regression learns a regularized linear score with target-specific effects. A group contributes a positive example weighted by k and a negative example weighted by n minus k. CatBoost fits nonlinear interactions using the same vote counts expressed as a fraction and a weight. Both data losses correspond to the binomial negative log likelihood.

## 7. Protocol and score (3:11–3:48)

[Point to the three aggregation levels.]

We choose a model using three painting-disjoint folds of Train. Each fitting fold recomputes its priors. The revised primary criterion averages the multilingual score across those folds. Development has a fixed organizer reveal pattern. We score the probability assigned to each vote in bits, average paintings within each directed pair, average source partners within each target, then average targets. The third step gives every supported language equal weight in the global score.

## 8. Results (3:48–4:40)

Binomial logistic wins multilingual cross-validation at 0.670 bits per vote and wins every fold. The historical Swahili criterion narrowly chooses Shrinkage 0.5. On Development, binomial logistic improves the baseline by 0.064 bits, about 8.1 percent. It improves 19 of 21 target languages. Indonesian and Kyrgyz are the exceptions. The paired interval resamples paintings and recalculates the full score. CatBoost gives the lowest observed Development loss, at 0.728 bits. The difference between this result and the training-fold ranking matters for model selection.

## 9. Multilingual contributions (4:40–5:05)

To measure source contributions, I remove one revealed language at a time, regenerate its features, and rerun the same fitted model. Every comparison uses the exact same affected paintings. A positive change means removal increased loss. Different source-target pairs use different sets of paintings. The support matrix is essential for interpreting the colors.

## 10. Swahili case study (5:05–5:45)

[Point to the zero line and the support counts.]

Swahili is a target on 28 paintings with 20 observed source partners. This chart shows all 20 omissions for the globally selected model. The number in parentheses is the number of paintings where that source could be removed. On the same Swahili subset, Shrinkage 0.5 improves the official loss from 0.849 to 0.779 bits. CatBoost attains 0.773. The omission patterns depend on both the model and the other revealed languages.

## 11. Two artwork cases (5:45–6:20)

On Dürer's print, seven source shares are at most one half. The logistic forecast moves towards zero, matching the direction of the five negative Vietnamese votes. For Rembrandt, four of five Swahili votes are positive, although the six sources disagree. Logistic predicts 26 percent and scores worse than the blend. These cases show when transfer helps and what happens when the revealed groups differ from the hidden group.

## 12. Conclusions (6:20–6:45)

Multi-source prediction reduces held-out loss across most target languages. The training criterion selects a relatively simple binomial model. Source omissions expose conditional dependence on particular inputs. Uneven support and small vote counts limit individual language claims. All reported results use Development data. Final Evaluation will require its own organizers' results.

## 13. Complementary ST3 (6:45–7:40)

ST3 asks a separate question. Here the input is the painting and the target-language identity, and the output is a positive vote probability. The local experiment uses frozen SigLIP 2 features with either a visual logistic or a visual residual head. The organizer publishes a CLIP reference.

The primary contrast score computes Pearson correlation across languages within a painting, then averages eligible paintings. The visual logistic head obtains 0.464 local contrast and 0.751 multilingual log loss. The residual head obtains 0.431 and 0.774. The organizer's CLIP scores are 0.448 and 0.750. Swahili losses are 0.981 for the prior, 0.835 for the logistic head and 0.852 for the residual head. That local experiment used a Swahili weight of one.

[Pause and advance to Questions.]

## 14. Questions (7:40)

Thank you. I welcome your questions.
