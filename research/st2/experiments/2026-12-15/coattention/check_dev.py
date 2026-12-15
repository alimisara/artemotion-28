"""Recompute co-attention experiment metrics against official released Development data."""
from pathlib import Path
import json,os,sys
import numpy as np
import pandas as pd
root=Path(os.environ.get('ARTEMOTION_REPO','repo')).resolve()
sys.path.insert(0,str(root))
from research.data import KEYS, load_annotations, load_phase, sentiment_groups
from research.metrics import st2_scores

out = Path('st2dec15cross')
keys = KEYS['st2']
phase = load_phase(root, 'st2')
votes = sentiment_groups(load_annotations(root))
gold = votes.query("split == 'val'").rename(columns={'language':'target_language'})
scored = pd.read_csv(out / 'cross_scored.csv')
report = json.loads((out / 'cross_result.json').read_text())
checked = scored.merge(phase[keys + ['source_p_positive']], on=keys, how='outer',
                       validate='one_to_one', indicator=True, suffixes=('', '_official'))
assert len(checked) == 2320 and checked.painting.nunique() == 83 and checked.target_language.nunique() == 21
assert checked['_merge'].eq('both').all()
np.testing.assert_allclose(checked.source_p_positive, checked.source_p_positive_official, atol=1e-12, rtol=0)
checked = checked.merge(gold[['painting','target_language','k','n']],
                        on=['painting','target_language'], how='left', validate='many_to_one',
                        suffixes=('', '_official'))
assert checked.k.eq(checked.k_official).all() and checked.n.eq(checked.n_official).all()
for variant, expected in report['dev'].items():
    assert checked[variant].between(0,1,inclusive='neither').all()
    scores = st2_scores(checked.assign(p_positive=checked[variant]))
    np.testing.assert_allclose(scores['log_loss'], expected, atol=1e-12, rtol=0)
    print(variant, json.dumps({k: v for k, v in scores.items() if k != 'by_target'}, sort_keys=True))
