# ST1 December 15 alternative experiments

The [SGD TF–IDF + DINOv2](TFIDF_DINOV2.md) model was the strongest of these three variants.
All use official Train labels, three painting-disjoint Train folds for
selection, and the 8,057 scored Development captions in 28 languages.
Dev labels are used for reporting, not choosing the models.

| Model | Text macro-F1 | Multimodal macro-F1 | Multimodal Swahili |
|---|---:|---:|---:|
| Complement Naive Bayes + DINOv2 (control) | .32287 | .34793 | .41459 |
| SGD + NB, uncertainty-gated SigLIP2 | .55115 | .55578 | .57216 |
| SGD + DINOv2 (published reference) | .54999 | .55909 | .55552 |

The naive Bayes control compared smoothed feature mass within each emotion to the other classes. The ensemble standardized logistic and naive Bayes scores using their out-of-fold scales. The selected SigLIP 2 correction assigned more weight to images when the top text scores were close.
