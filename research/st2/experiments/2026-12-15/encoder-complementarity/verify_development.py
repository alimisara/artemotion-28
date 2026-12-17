"""Validate finished ST2 prediction columns against official Development inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from research.data import KEYS, load_annotations, load_phase, sentiment_groups
from research.metrics import st2_scores

def verify(artifacts, scored, candidates):
    root = Path(artifacts)
    key = KEYS['st2']
    phase = load_phase(root, 'st2')
    votes = sentiment_groups(load_annotations(root))
    gold = votes.loc[votes.split.eq('val'), ['painting','language','k','n']].rename(columns={'language':'target_language'})
    original = pd.read_csv(scored)
    relevant = original[key + candidates].merge(
        phase[key + ['source_p_positive']], on=key, how='outer',
        validate='one_to_one', indicator=True)
    assert len(relevant) == 2320 and relevant.painting.nunique() == 83
    assert relevant.target_language.nunique() == 21 and relevant['_merge'].eq('both').all()
    relevant = relevant.merge(gold, on=['painting','target_language'], how='left', validate='many_to_one')
    assert relevant.k.notna().all() and relevant.n.ge(5).all()
    if {'k','n'} <= set(original):
        audit = original[key + ['k','n']].merge(relevant[key + ['k','n']], on=key, validate='one_to_one', suffixes=('', '_official'))
        assert audit.k.eq(audit.k_official).all() and audit.n.eq(audit.n_official).all()
    out = {}
    for variant in candidates:
        assert relevant[variant].between(0,1,inclusive='both').all()
        res = st2_scores(relevant.assign(p_positive=relevant[variant]))
        out[variant] = {k: float(v) for k,v in res.items() if k in ('log_loss','jsd','shift_correlation')}
    return out

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifacts')
    parser.add_argument('scored')
    parser.add_argument('candidates', nargs='+')
    args = parser.parse_args()
    print(json.dumps(verify(args.artifacts, args.scored, args.candidates), indent=2))
