"""Train-only robustness gate for the eight-emotion ST2 auxiliary head."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from spatial_emotion import anchor, auxiliary, load_spatial, prepare, train_counts, S


def gates(rows):
    src = rows.drop_duplicates(S + ['source_language']).copy()
    ag = src.groupby(S).source_p_positive.agg(['size', 'std'])
    size = rows[S].join(ag, on=S)['size'].to_numpy()
    std = rows[S].join(ag, on=S)['std'].fillna(0).to_numpy()
    return {'identity': np.zeros(len(rows)), 'constant': np.full(len(rows), .10),
            'small_panel': .10 * (size <= 4), 'large_panel': .10 * (size > 4),
            'low_disagreement': .10 * (std <= .25),
            'high_disagreement': .10 * (std > .25),
            'small_high_disagreement': .10 * ((size <= 4) & (std > .25))}, size, std


def loss(rows, p):
    p = p.clip(.01, .99)
    y = (rows.k / rows.n).to_numpy()
    return -y*np.log2(p)-(1-y)*np.log2(1-p)


def run(annotations, features):
    bank = load_spatial(features)
    train = train_counts(annotations)
    rows = prepare()
    scores = []
    for fold in sorted(rows.fold.unique()):
        d = rows[rows.fold.eq(fold)]
        fit = train[~train.painting.isin(d.painting)]
        p = auxiliary(d, fit, bank)
        ref = expit(anchor(d.filter(regex='^f_').rename(columns=lambda k:k[2:]))).clip(.01,.99)
        rules, n, s = gates(d)
        base = loss(d, ref)
        strata = {'small_panel': n <= 4, 'large_panel': n > 4,
                  'low_disagreement': s <= .25, 'high_disagreement': s > .25}
        w = d.w.to_numpy()
        out = {'fold': int(fold), 'anchor_loss': float(w @ base), 'rules': {}}
        for name, g in rules.items():
            delta = loss(d, ref + g*(p-ref))-base
            out['rules'][name] = {'overall': float(w @ delta)}
            for key, m in strata.items():
                out['rules'][name][key] = float(np.average(delta[m], weights=w[m]))
        scores.append(out)
    np.testing.assert_allclose(np.mean([v['anchor_loss'] for v in scores]),
                               .6456085250591584, atol=1e-10, rtol=0)
    choices = []
    for test in scores:
        fit = [f for f in scores if f['fold'] != test['fold']]
        # A replacement must not worsen any supported stress stratum.
        eligible = [name for name in rules if name != 'constant'
                    and all(max(f['rules'][name].values()) <= 1e-12 for f in fit)]
        chosen = min(eligible, key=lambda name: np.mean([f['rules'][name]['overall'] for f in fit]))
        choices.append({'fold':test['fold'], 'choice':chosen, **test['rules'][chosen]})
    return {'folds':scores, 'outer_choices':choices,
            'passes_gate': bool(choices[0]['choice'] != 'identity'
                                and len({c['choice'] for c in choices})==1
                                and all(c['overall']<0 and max(c[k] for k in strata)<=1e-12
                                        for c in choices))}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--features', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.annotations, a.features), indent=2))
