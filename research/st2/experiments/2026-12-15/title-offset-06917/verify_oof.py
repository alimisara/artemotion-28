"""Verify and score released ST2 title-offset Train out-of-fold predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import KEYS, load_annotations, sentiment_groups
from research.metrics import st2_scores
from research.st2.model import SCENARIO, simulate

KEY = KEYS['st2'] + ['mask', 'fold']
COLUMN = 'p_positive'

def verify(repo, folder, expect=None):
    repo = Path(repo)
    folder = Path(folder)
    groups = sentiment_groups(load_annotations(repo).query("split == 'train'"))
    spec = pd.read_csv(repo/'results/original-st2/painting_folds.csv')
    assert spec.painting.is_unique and set(groups.painting) == set(spec.painting)
    simu = simulate(groups, 4, 815)
    expected = simu.sources.merge(simu.targets, on=SCENARIO, validate='many_to_many')
    expected = expected.merge(spec[['painting', 'fold']], on='painting', validate='many_to_one')
    assert not expected.duplicated(KEY).any()
    ref = json.loads(Path(expect).read_text()) if expect else None
    manifest = {'model': 'title_delta|0.25', 'split': 'train', 'mask_seed': 815, 'masks_per_painting': 4, 'folds': []}
    for fold, gold in expected.groupby('fold', sort=True):
        name = f'fold-{fold}.csv.gz'
        file = folder/name
        pred = pd.read_csv(file, float_precision='round_trip')
        assert list(pred.columns) == KEY + [COLUMN], name
        assert pred[COLUMN].between(0, 1, inclusive='neither').all(), name
        check = gold.merge(pred, on=KEY, how='outer', validate='one_to_one', indicator=True)
        assert check['_merge'].eq('both').all(), name
        loss = float(st2_scores(check)['log_loss'])
        if ref:
            np.testing.assert_allclose(loss, ref['cv'][int(fold)][manifest['model']], atol=1e-12, rtol=0)
        manifest['folds'].append({'file': name, 'rows': len(pred), 'paintings': pred.painting.nunique(),
                                  'sha256': hashlib.sha256(file.read_bytes()).hexdigest(),
                                  'log_loss': loss})
    manifest['rows'] = sum(x['rows'] for x in manifest['folds'])
    manifest['paintings'] = sum(x['paintings'] for x in manifest['folds'])
    manifest['mean_fold_log_loss'] = float(np.mean([x['log_loss'] for x in manifest['folds']]))
    return manifest

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', default='.', help='Research checkout containing the official annotations and folds')
    ap.add_argument('--folder', default=Path(__file__).resolve().parent)
    ap.add_argument('--expect', help='Optional original aggregate title_metrics.json')
    opt = ap.parse_args()
    print(json.dumps(verify(opt.repo, opt.folder, opt.expect), indent=2))
