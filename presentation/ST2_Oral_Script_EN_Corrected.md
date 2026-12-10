# Multilingual Cross-Cultural Sentiment Prediction

**Alimi Sara Gankou** · ArtEmotion-28 · ST2

The timings include transitions and total 7 minutes 40 seconds. The Questions slide opens the discussion.

## 1. Opening (0:00–0:10)

I’m Alimi Sara Gankou. This is my ArtEmotion-28 study on multilingual sentiment prediction, with a focus on Swahili.

## 2. Problem and Data (0:10–1:20)

My question is whether combining sentiment from several languages helps predict the sentiment share of a hidden language.

This example is Carlo Crivelli’s *Two Apostles*. Among the revealed annotation groups, the positive shares are 80 percent in Chinese, 80 percent in Hausa, 100 percent in Igbo and zero in Korean. What share would we predict for the hidden Swahili group? We have the same painting and several observed shares, and we need a probability for the target language. The painting illustrates the annotations. The model receives the revealed shares and their language labels.

Train has 16,019 eligible painting–language groups. Here I call the official public Development phase Val. It supplies 2,320 requested triples on 83 paintings, with 21 target languages. Swahili is a target on 28 paintings.

## 3. Method (1:20–2:40)

The official blend uses one revealed source at a time. It gives 55 percent weight to the observed source share and 45 percent to the target’s average share in Train.

Shrinkage uses all the revealed sources. For each source, we subtract its own training prior, so we work with how far this painting differs from that source’s usual positive share. We average those differences, pull the average toward zero, and add it to the target prior. The factor m over m plus lambda gives the revealed evidence more weight when more sources are available.

We also compare two learned approaches with access to the revealed sources. Binomial logistic makes a regularized linear prediction and weights groups by their vote counts. CatBoost can learn nonlinear interactions between the revealed source information and the target. All candidates are trained on multilingual data, with paintings kept separate across the three training folds.

## 4. Results (2:40–4:00)

Lower log loss is better. We first average paintings for each ordered source and target pair, then source partners for each target, and finally the target languages.

The official blend scores 0.795 bits per vote on Val. CatBoost has the lowest observed loss, at 0.728 bits per vote. That is a reduction of 0.068 bits, or 8.5 percent. Binomial logistic scores 0.731. Shrinkage scores 0.737, a reduction of 0.059 bits, or 7.4 percent.

To estimate uncertainty, we resampled whole paintings 2,000 times and recalculated both losses on the same draw. The 95 percent interval for CatBoost’s reduction over the official blend runs from 0.045 to 0.089 bits. The corresponding interval for Shrinkage runs from 0.037 to 0.081 bits. Each comparison uses the same official blend as its reference.

## 5. Analysis across target languages (4:00–4:55)

Each point shows CatBoost’s Val gain over the official blend for one target. Points to the right of zero indicate lower loss. The numbers beside the labels count the paintings for each target. Orange highlights the labels associated predominantly with African language communities.

CatBoost improves 19 of the 21 targets. Indonesian and Kyrgyz are the exceptions in the point estimates. The horizontal lines show paired 95 percent intervals where there are at least ten paintings. These are exploratory language-level estimates. The sparse targets shown without intervals should be interpreted cautiously.

## 6. Swahili source contributions (4:55–6:05)

This chart repeats the source-omission analysis for CatBoost and shows all 20 Swahili partners. For each source, we compare predictions on the same paintings, before and after removing that source. A positive bar means the omission raised loss. A negative bar means the omission lowered loss.

Omitting Yoruba raised loss by about 0.036 bits on 15 paintings. Omitting Indonesian lowered it by about 0.036 bits on six paintings. The two comparisons cover different paintings with different companion sources. Each describes how CatBoost responds to a particular omission.

## 7. Two Swahili artwork cases (6:05–6:55)

Here is the answer to the opening example. For Crivelli, three of the five Swahili votes are positive. CatBoost predicts 59.9 percent, almost exactly the observed 60 percent. The mean blend forecast is 63.2 percent, and Shrinkage gives 57.4 percent.

The Rembrandt painting shows a different outcome. The six revealed shares are listed alongside it. Four of the five Swahili votes are positive, but CatBoost predicts 31.4 percent. The mean blend forecast is 47.6 percent, and Shrinkage gives 33.2 percent. These two examples illustrate the range of errors behind the aggregate score.

## 8. Limitations and Next Steps (6:55–7:40)

Support differs across languages, and five votes give an uncertain picture of sentiment. The source-removal results apply to the paintings where those sources were revealed.

I would compare CatBoost with a small neural model that learns how to weight the revealed sources. I would then test features extracted directly from the paintings using a frozen image encoder. Evaluating both versions on the same held-out paintings would show whether the images add useful information beyond the revealed votes. Thank you.

## 9. Questions (7:40)

I welcome your questions.
