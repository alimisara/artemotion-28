# Multilingual sentiment estimation

This experiment compared statistical shrinkage, binomial models and tree-based predictors of the positive vote share. Each training split held out complete paintings. The multilingual objective averaged losses hierarchically across source and target languages.

The [single-source analysis](../../notebooks/st2_single_source.ipynb) isolates the information provided by one language. The [multilingual analysis](../../notebooks/st2_multilingual_analysis.ipynb) compares shared predictions across source groups. The [visual experiment](../../notebooks/st2_multimodal_siglip2.ipynb) adds SigLIP 2 representations.
