# Multilingual score fusion

The [training experiment](ST1_Full_Fusion.ipynb) combined out-of-fold lexical, XLM-R and hybrid scores across 152,447 captions. A second histogram-based classifier used the score differences, hybrid probabilities and neighbour evidence. The selected coefficient of 0.60 scales the difference between standardized scores.

The [fold comparison](fusion_scores.csv) gave 0.55254 against 0.54212 for the rebuilt multimodal model. Second-stage training used the other folds’ predictions. Their base learners could have seen the current holdout, so the comparison is exploratory.

The [development experiment](ST1_Dev.ipynb) kept the coefficient fixed. The lexical model reached its ten-pass limit and the three logistic classifiers reached 250 iterations. [Development metrics](dev_report.json) and [language scores](dev_languages.csv) cover 28 languages.
