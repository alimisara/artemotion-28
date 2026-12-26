"""Empirical Bayes transfer using fold-fitted title kernels and revealed panels."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from dot_cv import prepare, votes, T, S
from refine import adjust

BANK=Path('../results/st2-visual-ablation/openclip_embeddings.npz')
BLEND=.20
def anchor(x):
    return expit(adjust(x.scale.to_numpy(),.5,1,.5)+.2*np.tanh(x.surprise.to_numpy())*x.prior.to_numpy()).clip(.01,.99)

def fit_predict(d, fit):
    names=np.sort(fit.painting.unique())
    query=np.sort(d.painting.unique())
    assert not set(names)&set(query)
    langs=np.sort(fit.language.unique())
    assert set(d.target_language)<=set(langs)
    assert set(d.source_language)<=set(langs)
    prior=fit.groupby('language')[['k','n']].sum().reindex(langs)
    pi=(prior.k/prior.n).values
    k=fit.pivot(index='painting',columns='language',values='k').reindex(index=names,columns=langs).values
    n=fit.pivot(index='painting',columns='language',values='n').reindex(index=names,columns=langs).values
    present=np.isfinite(n)
    post=(np.nan_to_num(k)+3*pi)/(np.nan_to_num(n)+3)
    # For observed source language, approximate fraction uncertainty from
    # a beta posterior and sampling variance of a new group's fraction.
    count=fit.groupby('language').n.median().reindex(langs).values
    variance=np.maximum(.025,post*(1-post)*(1/(np.nan_to_num(n)+4)+1/count))
    # Missing source labels use marginal language distribution, not a
    # zero deviation; extra variance limits artificial matching.
    variance=np.where(present,variance,.12)
    bank=np.load(BANK,allow_pickle=False)
    lookup={p:i for i,p in enumerate(bank['paintings'])}
    assert (set(names) | set(query)) <= set(lookup)
    nx=bank['x'][[lookup[p] for p in names]].astype(float)
    qx=bank['x'][[lookup[p] for p in query]].astype(float)
    nx/=np.linalg.norm(nx,axis=1,keepdims=True)
    qx/=np.linalg.norm(qx,axis=1,keepdims=True)
    vis=qx@nx.T
    # No captions and no target annotations. Identifier suffix is title.
    def title(p):
        return p.split('_',1)[-1].replace('-',' ')
    vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,sublinear_tf=True)
    nt=vec.fit_transform([title(p) for p in names])
    qt=vec.transform([title(p) for p in query])
    txt=(qt@nt.T).toarray()
    qindex={p:i for i,p in enumerate(query)}
    lindex={l:i for i,l in enumerate(langs)}
    vals=d.drop_duplicates(S+['source_language'])
    panels=vals.groupby(S,sort=False)
    target=d.drop_duplicates(T).reset_index(drop=True)
    pred={m:np.empty(len(target)) for m in ('panel','visual','visual_title')}
    for key,indices in target.groupby(S,sort=False).indices.items():
        src=panels.get_group(key)
        js=[lindex[l] for l in src.source_language]
        r=src.source_p_positive.values
        # Tempered Gaussian composite likelihood (fixed average over visible
        # languages), preventing collapse when many languages are revealed.
        ll=-.5*((r-post[:,js])**2/variance[:,js]+np.log(variance[:,js])).mean(axis=1)*3
        i=qindex[key[0]]
        for mode in pred:
            logw=ll.copy()
            if mode!='panel':
                logw+=8*vis[i]
            if mode=='visual_title':
                logw+=3*txt[i]
            for ix in indices:
                j=lindex[target.target_language.iloc[ix]]
                available=present[:,j]
                w=np.exp(logw[available]-logsumexp(logw[available]))
                # Expected smoothed target vote share of comparable paintings.
                pred[mode][ix]=w@post[available,j]
    assert all(np.all(np.isfinite(q)) for q in pred.values())
    return target,pred

def cv():
    d=prepare()
    g=votes('train')
    results=[]
    for f in range(3):
        sub=d[d.fold==f].copy()
        fit=g.loc[~g.painting.isin(sub.painting)]
        sub['weight']=sub.groupby(T).w.transform('sum')
        target,pred=fit_predict(sub,fit)
        x=target.filter(regex='^f_').rename(columns=lambda k:k[2:])
        p=anchor(x)
        y=(target.k/target.n).to_numpy()
        w=target.weight.to_numpy()
        def loss(q):
            q=q.clip(.01,.99)
            return float(-np.sum(w*(y*np.log2(q)+(1-y)*np.log2(1-q))))
        base=loss(p)
        row={'fold':f,'paintings':int(target.painting.nunique()),'reference':base}
        for m,q in pred.items():
            b=loss((1-BLEND)*p+BLEND*q)
            row[m]={'standalone':loss(q),'blend':b,'delta':b-base}
        results.append(row)
        print(row,flush=True)
    out={'blend':BLEND,'folds':results,'reference_mean':float(np.mean([r['reference'] for r in results]))}
    out['promote_visual_title']=all(r['visual_title']['delta']<0 and r['visual_title']['blend']<r['visual']['blend'] for r in results)
    print(out,flush=True)
    Path('empirical_kernel/train.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    cv()
