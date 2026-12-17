# ST1 · Multilingual emotion classification

The model predicts one of eight emotions for a caption. A text-only branch and a multimodal branch share the same text scores.

1. **Lexical features.** Word and character TF-IDF features feed a logistic classifier and a complement naive Bayes model. The labels of the eight most similar captions in the same language supply an additional correction.
2. **Contextual features.** A frozen XLM-R Base encoder maps each caption to a vector. Separate classifiers score lexical features, contextual features and their concatenation. A boosted classifier combines these scores with the lexical reference.
3. **Image evidence.** Ridge regression, nearest neighbours and a shallow neural network use DINOv2 Small features to correct the emotion scores. The text-only branch remains independent of the image.

| Experiment | Scope | Macro-F1 |
|:--|:--|--:|
| [Lexical retrieval](LEXICAL_NEIGHBORS.md) | Earlier multimodal Development | 0.56634 |
| [Multilingual fusion](full_fusion/) | Train, three folds | 0.55254 |
| Extended text classifier | Development | 0.56730 |
| Extended multimodal classifier | Development | **0.56847** |

The [pilot study](xlmr_pilot/) used 90 paintings. The [full comparison](full_fusion/fusion_scores.csv) used all 1,572 training paintings. The [language breakdown](full_fusion/dev_languages.csv) compares both branches on Development.
