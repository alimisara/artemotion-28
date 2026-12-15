# ArtEmotion-28 ST2: December 15 Development experiments

We predict each hidden target-language sentiment share from the artwork and
the complete panel of **officially revealed** source-language shares. We
select variants using three non-overlapping Train painting folds (four fixed
simulated test masks per painting, seed 815). Development is a separate
diagnostic on 2,320 triples covering 83 paintings, not a model selection split
and not the final Evaluation. The scorer is the organizer-compatible
hierarchical log loss in bits per annotator; lower is better. The paired
bootstrap resamples paintings, not individual triples.

| Variant | Development | Interpretation |
|:--|--:|:--|
| DINOv2 rank-8 reference | 0.692651975 | Original comparator |
| Preset revealed-vote-coherence calibration | 0.692152926 | Improved all three Train folds; modest Development change (delta CI −0.001807 to +0.000673) |
| Count-aware visual covariance blend | 0.697162878 | Did not improve Development |
| Binomial logistic-normal conditional blend | 0.693784440 | Did not improve Development |
| Joint image/panel kernel blend | 0.692884507 | Did not improve the calibrated reference |
| Art-style group-robust kernel blend | 0.692910993 | Did not improve the calibrated reference |
| Art-style group-robust differential | 0.692136740 | Negligible point gain; two Train folds worse |
| Identifier-title correction, test-only | 0.691749865 | Development improvement only; all three Train folds worse; not promoted |

The 0.6800 target was not reached. The public files are source and aggregate
metrics only. No row-level predictions, model weights, feature caches, or
annotation files are distributed here.

## Apply the fixed coherence rule

This executable reuses a predictions ZIP supplied by the user, not stored here.
It needs an research checkout with the study tables and organizer-compatible evaluation
scripts, and the phase input corresponding to that ZIP.

```sh
python -m pip install -r /path/to/dec15/requirements.txt
python /path/to/dec15/apply_temperature.py \
  --official-repo /path/to/alimisara-artemotion-28 \
  --phase-input /path/to/alimisara-artemotion-28/phase_inputs/dev/st2_test.csv \
  --reference /path/to/reference.zip --output /path/to/calibrated.zip
```

All calibration uses only the phase's revealed shares and Train language
marginals. The rule adjusts the reference logit's departure from the
Train-language prior based on source-panel size and residual agreement. An
exact reproduction of the aggregate table requires the matching original
DINO reference probabilities and the matching out-of-fold reference, not
a replacement baseline. The executable itself works on any conforming
reference ZIP using the same official input.

## Replay the comparative experiments

Run from a separate writable artifacts directory; keep it out of version
control. Set `ARTEMOTION_REPO` to the absolute path of an `alimisara/artemotion-28`
checkout on `research/st2-multilingual`. The pure organizer checkout may
not contain the `research/` modules or `results/original-st2/painting_folds.csv`.
Use the research checkout for its tools and the upstream official data files.
For the exact historical experiments
the local artifacts directory requires:

- Reference Development predictions ZIP named
  `ST2_Development_DINO_Adapte_0.69265.zip` and its matched Train OOF file
  `st2_dino_rank8_anchor_oof.csv.gz` (columns: unique painting/source/target/mask
  key, `fold`, `gate_anchor`). They are deliberately not checked in.
- Local frozen feature banks keyed by painting (arrays `paintings`, `features`):
  `siglip2_frozen_features.npz`, `openclip_frozen_features.npz`,
  `dinov2_st2_features.npz`, `dinov2_280_st2_features.npz`, and
  `dinov2_base_st2_features.npz`. The covariance tests use the first three.
- For the optional title comparison, a local multilingual E5-small encoder
  (Hugging Face `intfloat/multilingual-e5-small`, revision
  `614241f622f53c4eeff9890bdc4f31cfecc418b3`; the scripts never fetch the weights automatically). Its input is only the official artwork identifier's
  title fragment, excluding artist and terminal date, not annotation captions.

```sh
export ARTEMOTION_REPO=/absolute/path/to/alimisara-artemotion-28
export SCRIPTS=/absolute/path/to/dec15
python "$SCRIPTS/panel_temperature.py"
python "$SCRIPTS/apply_temperature.py" --official-repo "$ARTEMOTION_REPO" \
  --phase-input "$ARTEMOTION_REPO/phase_inputs/dev/st2_test.csv" \
  --reference ST2_Development_DINO_Adapte_0.69265.zip \
  --output ST2_Development_Calibration_Coherence_Experimentale_0.69215.zip
python "$SCRIPTS/panel_cov.py"
python "$SCRIPTS/panel_binomial.py"
python "$SCRIPTS/kernel_regression.py"
# Optional title experiment
ST2_TITLE_ENCODER=/path/to/local/e5-small python "$SCRIPTS/encode_titles.py"
python "$SCRIPTS/title_prior.py"
```

The runners write results and local predictions to `st2dec15pm/` and
`st2dec15night/` inside the artifacts directory. Never publish these
generated directories wholesale. Files matching `*_metrics.json` here
contain aggregate scores and intervals, not individual records.
