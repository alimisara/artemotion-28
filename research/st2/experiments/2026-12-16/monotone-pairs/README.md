# Shape-constrained pair transfer (ST2)
Monotone response curves map source-language vote fractions, centered by
their Train means, to target-language response. Target-specific pooled
curves supply the fallback. Pair-specific corrections are shrunk by
sample support and averaged across all revealed languages. No visual model
or new target votes are used. The fixed candidate grid is compared on
three disjoint Train painting folds; Development is scored once after lock.
The .691749865 title-only correction is a Development comparator, not an
independently validated replacement. The .679973 Development-tuned result
is not used.

Run from a writable artifacts directory with the three local historical
inputs: the calibrated reference ZIP, its matched Train OOF file, and
the title comparator ZIP under their names in the runner. Set ARTEMOTION_REPO
to the organizer-derived research checkout and use its sibling reproduce
utilities. No prediction archives are distributed here. The experiment
stores aggregate fold checkpoints only.

```
ARTEMOTION_REPO=/path/to/artemotion-28 OPENBLAS_NUM_THREADS=1 python /path/to/monotone-pairs/run.py
```

## Result

The locked residual was 0.69216129 on 2,320 official Development rows and 83 paintings, versus 0.69215293 for the calibrated reference and 0.69174987 for the title comparator. The paired interval crosses zero. The Train mean also worsened, so the reference remains unchanged. No submission was made.
