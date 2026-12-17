# ST3 · Image-only sentiment prediction

The model estimates the fraction of positive responses for each target language from a painting. At inference it receives the image and the language identifier. Captions and observed votes are unavailable.

The [visual model](experiments/) combines normalized features from SigLIP 2, OpenCLIP and two DINOv2 variants. Training groups with fewer than five votes receive reduced weight. [Language coupling](experiments/dec16/) estimates shared errors across groups after removing the common painting effect.

A language-specific calibrator adjusts the predicted probabilities. A [spatial correction](experiments/dec16/ranking/) adds information from nine DINOv2 image regions. Mean within-painting correlation rose from 0.47539 to 0.48182 after calibration and to **0.48290** after spatial correction. The final log loss was 0.76290 bits per vote.
