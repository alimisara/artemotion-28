# ST2: conditioning on correlations in the revealed vote panel

The base is the 0.687739 Development conditional calibration on the title model, not a new Codabench submission. The extension estimates how the pattern of revealed votes, rather than their mean alone, should change each target language. The observed covariance is shrunk by the number of paintings shared by each pair of languages and projected onto positive eigenvalues. A five-vote noise term stabilizes conditioning. The update is centered across languages and added to the incumbent logit. No annotations from Development are read in this comparison.

Every fit excludes its evaluation paintings; hierarchical loss uses the same three Train folds, four masks, and 176,920 triples as the title release. With a fixed shrinkage coefficient of 0.125 the three fold changes were −0.000653, +0.004595, and −0.000346. The lowest pooled loss kept the incumbent (0.645609 Train mean). Selecting the coefficient on two folds picked 0.25 when fold 1 was left out, worsening that fold by +0.010453. This diagnostic still reuses the released upstream OOF forecasts; it is not a nested DINOv2 retraining. **Rejected on Train; no Development predictions generated.** Full aggregates are in `train-results.json`.

## Replay

Use the official files and the calibration dependencies on the [system-paper branch](https://github.com/alimisara/artemotion-28/tree/research/system-paper/research/st2/experiments/2026-12-16/oof-calibration). In a checkout of that branch, put this experiment's `panel_conditioning.py` in a temporary directory. From the checkout root:

```sh
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/research/st2/experiments/2026-12-16/oof-calibration"
python /path/to/panel_conditioning.py
```

The default calculates only the Train diagnostics. The pre-specified guard requires every paired fold to improve and the leave-one-fold-out coefficient choices to do no harm before the optional Development command can write anything.
