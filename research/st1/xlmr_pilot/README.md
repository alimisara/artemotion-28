# ST1 · Frozen XLM-R and DINOv2 with a visual residual

The experiment separates two effects. First, it tests whether contextual multilingual features add information to lexical features. Second, it compares a matched painting with a deliberately mismatched painting while holding the text and classifier fixed.

## Protocol

Run ST1_XLMR_DINOv2.ipynb in Colab. N=90 reproduces the pilot. N=1572 requests a full Train run and needs more memory and time. The notebook downloads the public data at e6d812c and pinned model revisions. No phase submission is generated. The pilot used the embedded Python scripts on CPU, with PyTorch 2.16.0, Transformers 4.52.4 and scikit-learn 1.8.0. The notebook wrapper has not been run in Colab.

Seed 815 samples 90 training paintings, covering 8,892 captions in 28 languages. Three shuffled folds each hold out 30 entire paintings. Vocabulary, centering and classifiers use only the fit paintings. Scores average F1 over gold emotions within language, then over languages and folds equally. Sparse categories on this small sample make direct comparisons with full-data Development scores inappropriate.

The lexical branch combines word 1–2 and character 2–5 TF-IDF. Frozen XLM-R Base supplies mean-pooled final hidden states with padding excluded and a 64-token limit. The hybrid concatenates normalized lexical and centered contextual vectors, then normalizes again. All variants append a language indicator scaled by 0.25 and use multinomial logistic regression with inverse square-root class weights. The initial SAGA fit reached its iteration limit. The reported fits use L-BFGS throughout.

DINOv2 Small supplies the class token and mean patch vector from 168-pixel inputs. A regularized linear model adds eight corrections to frozen text logits by minimizing weighted cross-entropy on training examples. A permutation without fixed points replaces each held-out painting with a different held-out painting for the control. One permutation per fold does not quantify uncertainty across permutations.

This is an ablation with a simplified classifier. It omits the deployed system's stacked classifier, neighbor retrieval and neural image correction. An improvement here cannot establish an improvement over the full system.

## Pilot macro-F1 on Train

|Model|Fold 1|Fold 2|Fold 3|Mean|
|---|---:|---:|---:|---:|
|Hybrid|0.25837|0.31473|0.31354|0.29555|
|Hybrid+DINO|0.27615|0.33707|0.33487|0.31603|
|Hybrid+shuffled|0.26812|0.29242|0.31798|0.29284|
|TFIDF|0.22621|0.30635|0.27014|0.26757|
|TFIDF+DINO|0.23398|0.30566|0.28684|0.27549|
|TFIDF+shuffled|0.23289|0.27553|0.27429|0.26090|
|XLM-R|0.23458|0.25112|0.25355|0.24642|
|XLM-R+DINO|0.24412|0.26538|0.27240|0.26063|
|XLM-R+shuffled|0.23199|0.25203|0.26363|0.24922|

Adding XLM-R to TF-IDF with DINOv2 improves all folds and 19 of 28 language means. Replacing TF-IDF with XLM-R alone lowers mean performance. Matching the correct image beats the shuffled control in all three hybrid folds. Full Train replication remains necessary.
