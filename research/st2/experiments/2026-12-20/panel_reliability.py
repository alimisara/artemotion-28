"""Fit source-language reliability from Train and stress-test missing reveals."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from dot_cv import S, T, prepare, votes
from refine import adjust

def learning(fit):
    p = fit.groupby('language')[['k','n']].sum()
    p = (p.k+3.5)/(p.n+5)
    z = fit[['painting','language','p_positive']].copy()
    z['r'] = z.p_positive-z.language.map(p)
    a = z[['painting','language','r']]
    b = a.merge(a,on='painting')
    b = b[b.language_x.ne(b.language_y)]
    keys = ['language_x','language_y']
    b['xy']=b.r_x*b.r_y
    b['xx']=b.r_x**2
    pooled=b.xy.sum()/b.xx.sum()
    g=b.groupby(keys).agg(xx=('xx','sum'),xy=('xy','sum'),count=('xx','size'))
    g['slope']=((g.xy+6*pooled)/(g.xx+6)).clip(0,1.2)
    b=b.join(g.slope,on=keys)
    b['error']=(b.r_y-b.slope*b.r_x)**2
    mse=(b.groupby(keys).error.sum()+50*b.error.mean())/(g['count']+50)
    g['weight']=1/mse.clip(lower=.015)
    return p, g[['slope','weight','count']], float(pooled), float(1/b.error.mean())

def predictions(d, spec, stress):
    p,g,pooled,default_weight = spec
    q=d[T+['source_language','source_p_positive']].drop_duplicates()
    q=q.join(g,on=['source_language','target_language'])
    q['r']=q.source_p_positive-q.source_language.map(p).fillna(.67)
    q['slope']=q.slope.fillna(pooled)
    q['weight']=q.weight.fillna(default_weight)
    q['count']=q['count'].fillna(0)
    if stress != 'full':
        # Retain at least two sources when at least two are available.
        # Removal uses observed source features or Train co-occurrence only.
        field='r' if stress=='positive_removed' else 'count'
        sort=q.sort_values([field,'source_language'],ascending=[stress!='positive_removed',True])
        drop=(sort.groupby(T).cumcount()<2)&(sort.groupby(T).source_language.transform('size')-sort.groupby(T).cumcount()>2)
        q=sort[~drop].copy()
    q['weighted'] = q.r*q.slope*q.weight
    agg=q.groupby(T).agg(weighted=('weighted','sum'),weights=('weight','sum'),simple=('r','mean'))
    base=agg.index.get_level_values('target_language').map(p).to_numpy()
    base=np.where(np.isfinite(base),base,.67)
    agg['weighted']=(base+agg.weighted/agg.weights).clip(.01,.99)
    agg['simple']=(base+pooled*agg.simple).clip(.01,.99)
    out = d[T].join(agg[['weighted','simple']],on=T)
    assert out[['weighted','simple']].notna().all().all()
    return out

def loss(d,p):
    y=(d.k/d.n).to_numpy()
    return float(d.w.to_numpy() @ (-y*np.log2(p)-(1-y)*np.log2(1-p)))

def run():
    d=prepare()
    v=votes('train')
    rows=[]
    for f in sorted(d.fold.unique()):
        q=d[d.fold.eq(f)]
        fit=v[~v.painting.isin(q.painting)]
        assert set(q.painting).isdisjoint(fit.painting)
        spec=learning(fit)
        z=adjust(q.f_scale.to_numpy(),.5,1,.5)+.2*np.tanh(q.f_surprise)*q.f_prior
        ref=expit(z).clip(.01,.99)
        r={'fold':int(f),'reference':loss(q,ref),'stress':{}}
        for stress in ['full','positive_removed','rare_source_removed']:
            p=predictions(q,spec,stress)
            r['stress'][stress]={k:loss(q,p[k]) for k in ['simple','weighted']}
            if stress=='full':
                r['blend_delta']=loss(q,.9*ref+.1*p.weighted)-r['reference']
        rows.append(r)
    np.testing.assert_allclose(np.mean([r['reference'] for r in rows]),.6456085250591584,atol=1e-10,rtol=0.)
    return {'folds':rows,'passed':all(r['blend_delta']<0 for r in rows)}

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
