"""ST2: a style-centered visual residual estimated from Train votes."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.decomposition import PCA

from spatial_emotion import S, T, anchor, load_spatial, loss, prepare, votes

def style_map(path):
    data = pd.read_csv(path, usecols=['painting', 'art_style', 'split'])
    data = data[data.split.eq('train')].dropna().drop_duplicates(['painting','art_style'])
    assert data.painting.is_unique
    return data.set_index('painting').art_style

def predict(rows, fit, bank, styles, center):
    index, raw = bank
    fit = fit[fit.painting.isin(index) & fit.painting.isin(styles.index)]
    assert set(fit.painting).isdisjoint(rows.painting)
    pca = PCA(n_components=48, whiten=True, random_state=271, svd_solver='randomized')
    pca.fit(raw[index.get_indexer(fit.painting.unique())])
    X = pca.transform(raw).clip(-5,5)
    Z = X[index.get_indexer(fit.painting)]
    w = np.sqrt(fit.n.to_numpy())
    lang = fit.groupby('language')[['k','n']].sum()
    prior = (lang.k+3.5)/(lang.n+5)
    y = logit((fit.k+2*fit.language.map(prior))/(fit.n+2))-logit(fit.language.map(prior))
    y = y.to_numpy()
    if center:
        # Estimate the mapping from contrasts *within* each art style;
        # prediction never needs style metadata or style means.
        st = fit.painting.map(styles).to_numpy()
        for group in np.unique(st):
            m = st == group
            Z[m] -= np.average(Z[m], axis=0, weights=w[m])
            y[m] -= np.average(y[m], weights=w[m])
    coef = np.linalg.solve(Z.T@(w[:,None]*Z)+80*np.eye(Z.shape[1]), Z.T@(w*y))
    similarity = X@coef
    a = rows.drop_duplicates(S+['source_language']).copy()
    def score(frame,col):
        ix = index.get_indexer(frame.painting)
        return expit(logit(frame[col].map(prior).fillna(.67))+
                     np.where(ix<0,0.,similarity[np.maximum(0,ix)]))
    a['r'] = a.source_p_positive-score(a,'source_language')
    t = rows[T].drop_duplicates().join(a.groupby(S).r.mean(),on=S)
    t['estimate'] = (score(t,'target_language')+.7*t.r).clip(.01,.99)
    return rows[T].merge(t[T+['estimate']],validate='many_to_one').estimate.to_numpy()

def run(annotations, features):
    d,g = prepare(),votes('train')
    styles, bank = style_map(annotations), load_spatial(features)
    out = []
    for f in sorted(d.fold.unique()):
        rows = d[d.fold.eq(f)]
        ref = expit(anchor(rows.filter(regex='^f_').rename(columns=lambda k:k[2:]))).clip(.01,.99)
        fit = g[~g.painting.isin(rows.painting)]
        base = loss(rows,ref)
        row = {'fold':int(f),'reference':base,'overall':{},'heldout_styles':{}}
        for c in [False,True]:
            q = predict(rows,fit,bank,styles,c)
            row['overall'][str(c)]=loss(rows,.9*ref+.1*q)-base
        # Three most represented styles are never seen by the candidate head for this diagnostic.
        for name in styles.reindex(rows.painting.unique()).value_counts().index[:3]:
            idx = rows.painting.map(styles).eq(name).to_numpy()
            h = rows[idx].copy()
            fit_ex = fit[~fit.painting.map(styles).eq(name)]
            assert not fit_ex.painting.map(styles).eq(name).any()
            h['w'] /= h.w.sum()
            r = ref[idx]
            row['heldout_styles'][name] = {'paintings':int(h.painting.nunique()),'delta':{}}
            for c in [False,True]:
                q = predict(h,fit_ex,bank,styles,c)
                row['heldout_styles'][name]['delta'][str(c)] = loss(h,.9*r+.1*q)-loss(h,r)
        out.append(row)
    np.testing.assert_allclose(np.mean([r['reference'] for r in out]),.6456085250591584,rtol=0,atol=1e-10)
    return {'blend':.10,'folds':out, 'passed':all(r['overall']['True']<0 and
                 all(s['delta']['True']<=0 for s in r['heldout_styles'].values()) for r in out)}

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations',required=True)
    p.add_argument('--features',required=True)
    a = p.parse_args()
    print(json.dumps(run(a.annotations,a.features),indent=2))
