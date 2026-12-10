# Multilingual Cross-Cultural Sentiment Prediction

**Alimi Sara Gankou** · ArtEmotion-28 · ST2

The timings include transitions and total 7 minutes 30 seconds. The Questions slide opens the discussion.

## 1. Problem and Data (0:00–1:10)

I’m Alimi Sara Gankou. My question is whether combining sentiment from several languages helps predict the sentiment share of a hidden language.

This example is Carlo Crivelli’s *Two Apostles*. Among the revealed annotation groups, the positive shares are 80 percent in Chinese, 80 percent in Hausa, 100 percent in Igbo and zero in Korean. What share would we predict for the hidden Swahili group? We have the same painting and several observed shares, and we need a probability for the target language. The painting illustrates the annotations. The model receives the revealed shares and their language labels.

Train has 16,019 eligible painting–language groups. Here I call the official public Development phase Val. It supplies 2,320 requested triples on 83 paintings, with 21 target languages. Swahili is a target on 28 paintings.

## 2. Method (1:10–2:30)

The official blend uses one revealed source at a time. It gives 55 percent weight to the observed source share and 45 percent to the target’s average share in Train.

Shrinkage uses all the revealed sources. For each source, we subtract its own training prior, so we work with how far this painting differs from that source’s usual positive share. We average those differences, pull the average toward zero, and add it to the target prior. The factor m over m plus lambda gives the revealed evidence more weight when more sources are available.

We also compare two learned approaches with access to the revealed sources. Binomial logistic makes a regularized linear prediction and weights groups by their vote counts. CatBoost can learn nonlinear interactions between the revealed source information and the target. All candidates are trained on multilingual data, with paintings kept separate across the three training folds.

## 3. Results (2:30–3:50)

Lower log loss is better. We first average paintings for each ordered source and target pair, then source partners for each target, and finally the target languages.

The training-fold criterion selects binomial logistic. Its average multilingual fold loss is 0.670 bits per vote. In Val it reduces the official blend’s global loss from 0.795 to 0.731 bits per vote. That is an 8.1 percent reduction. To quantify uncertainty, we resampled whole paintings 2,000 times, keeping each pair of predictions together. The 95 percent interval for the reduction goes from about 0.039 to 0.088 bits.

CatBoost has the lowest observed Val score at 0.728 bits. Its paired difference from binomial logistic is small, and the interval for that difference includes zero. The selected model remains the one chosen from training folds.

## 4. Analysis across target languages (3:50–4:45)

Each point shows the global model’s Val gain over the official blend for one target. Points to the right of zero indicate lower loss. The numbers beside the labels count the paintings for each target. Orange highlights the labels associated predominantly with African language communities. It is there to help locate those targets.

The model improves 19 of 21 targets. Indonesian and Kyrgyz are the exceptions. The horizontal lines show the paired 95 percent intervals where there are enough paintings. Targets with few paintings give less stable estimates, and we read these individual intervals as exploratory.

## 5. Swahili source contributions (4:45–5:55)

For Swahili I use the original Shrinkage 0.5 experiment to isolate the contribution of each revealed source. The chart shows all 20 partners. For each source, we remove it from the same set of paintings and recompute the prediction. A positive bar means the omission raised loss. A negative bar means the omission reduced loss.

Omitting Yoruba raised loss by 0.021 bits on 15 paintings. Omitting Indonesian lowered loss by 0.056 bits on six paintings. The subsets and companion sources vary. Those differences describe prediction in this sample.

## 6. Swahili artwork case (5:55–6:45)

In this painting by Rembrandt, the six revealed positive shares range from zero to 80 percent. In the hidden Swahili group, four of the five votes are positive. The official blend predicts 48 percent on average across its six source-specific forecasts. Shrinkage gives 33 percent, binomial logistic gives 26 percent and CatBoost gives 31 percent.

The revealed annotations are mostly below their source priors in this case. The models transfer that weaker signal and underestimate the observed Swahili share. With five target votes, this is an illustration of one error, not a conclusion about Swahili speakers.

## 7. Limitations and Conclusions (6:45–7:30)

Multi-source prediction reduced Val loss for most targets. Binomial logistic ranked first when we selected across languages using Train. Source omission helps us see where the predictions depend on individual inputs.

Support differs across targets, and a small vote group is a noisy measurement. Language labels in this corpus describe annotation groups. To assess generalization, the selected model needs a separate Evaluation result. Thank you.

## 8. Questions (7:30)

I welcome your questions.
