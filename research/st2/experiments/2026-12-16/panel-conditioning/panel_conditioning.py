"""Train-only Gaussian conditioning of a vote panel, on top of the title model."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from dot_cv import K,S,T,design,load_phase,prepare,st2_scores,validate_zip,votes,write_submission
from refine import adjust

def anchor(x):
    return adjust(x.scale.to_numpy(),.5,1,.5)+.2*np.tanh(x.surprise.to_numpy())*x.prior.to_numpy()

def panel_correction(rows, fit):
    # Empirical cross-language covariance, shrunk by overlap and made PSD.
    langs=pd.Index(sorted(fit.language.unique()))
    pool=fit.groupby('language')[['k','n']].sum().reindex(langs)
    prior=(pool.k+3.5)/(pool.n+5)
    P=fit.pivot(index='painting',columns='language',values='p_positive').reindex(columns=langs)
    D=P-prior
    O=D.notna().to_numpy(float)
    Z=D.fillna(0).to_numpy()
    nn=O.T@O
    cov=(Z.T@Z)/np.maximum(nn+40.,1.)
    scale=prior.to_numpy()*(1-prior.to_numpy())
    # De-noise diagonal for a five-vote panel; floor and shrink account for limited overlap.
    noise=scale/5
    np.fill_diagonal(cov,np.maximum(np.diag(cov)-noise,.012))
    vals,v=np.linalg.eigh(cov)
    cov=(v*np.maximum(vals,.005))@v.T
    src=rows.drop_duplicates(S+['source_language'])
    targets=rows.drop_duplicates(T)[T].copy()
    result={}
    srcgroups=src.groupby(S,sort=False)
    for key,t in targets.groupby(S,sort=False):
        s=srcgroups.get_group(key)
        j=langs.get_indexer(s.source_language)
        keep=j>=0
        j=j[keep]
        r=s.source_p_positive.to_numpy()[keep]-prior.to_numpy()[j]
        n=len(j)
        if n:
            residual=np.linalg.solve(cov[np.ix_(j,j)]+np.diag(noise[j]),r)
            transfer=cov[:,j]@residual
            common=transfer.mean()
        for l in t.target_language:
            i=langs.get_indexer([l])[0]
            result[(*key,l)]=0. if (n==0 or i<0) else (transfer[i]-common)/max(scale[i],.1)
    return np.fromiter((result[key] for key in rows[T].itertuples(index=False,name=None)),float)

def loss(z,d):
    y=(d.k/d.n).to_numpy()
    p=expit(z).clip(.01,.99)
    return -d.w.to_numpy()*(y*np.log2(p)+(1-y)*np.log2(1-p))

def run():
    a=argparse.ArgumentParser()
    a.add_argument('--development',action='store_true')
    opt=a.parse_args()
    train=votes('train')
    d=prepare()
    scores=[]
    strengths=np.array([0.,.125,.25,.5,1.])
    for f in range(3):
        rows=d[d.fold.eq(f)]
        fit=train[~train.painting.isin(rows.painting)]
        corr=panel_correction(rows,fit)
        z=anchor(rows.filter(regex='^f_').rename(columns=lambda k:k[2:]))
        scores.append([float(loss(z+c*corr,rows).sum()) for c in strengths])
    scores=np.array(scores)
    np.testing.assert_allclose(scores[:,0].mean(),.6456085250591584,atol=1e-10,rtol=0.)
    delta=scores-scores[:,[0]]
    j=int(scores.mean(0).argmin())
    nested=[int(scores[np.arange(3)!=f].mean(0).argmin()) for f in range(3)]
    outer=[float(delta[f,i]) for f,i in enumerate(nested)]
    good=j!=0 and (delta[:,j]<0).all() and max(outer)<=0 and np.mean(outer)<0
    stats=dict(strengths=strengths.tolist(),fold_scores=scores.tolist(),paired_deltas=delta.tolist(),
               best_strength=float(strengths[j]),held_out_choice_strengths=strengths[nested].tolist(),
               held_out_choice_deltas=outer,passed=bool(good))
    if good and opt.development:
        phase=load_phase('.','st2')
        validate_zip('base69175.zip','st2',phase)
        rows=phase.merge(pd.read_csv('base69175.zip'),on=K,validate='one_to_one').assign(mask=0)
        assert len(rows)==2320 and rows.painting.nunique()==83
        assert set(rows.painting).isdisjoint(train.painting)
        z=anchor(design(rows,train))
        z1=z+strengths[j]*panel_correction(rows,train)
        sub=rows[K].assign(p_positive=expit(z1).clip(.01,.99))
        gold=votes('val')[['painting','language','k','n']].rename(columns={'language':'target_language'})
        def score(sub):
            joined=sub.merge(gold,validate='many_to_one')
            assert len(joined)==2320
            result=st2_scores(joined)
            return {k:float(v) for k,v in result.items() if np.isscalar(v)}
        stats['development_reference']=score(rows[K].assign(p_positive=expit(z).clip(.01,.99)))
        stats['development_candidate']=score(sub)
        write_submission('ST2_Panel_Conditioned.zip','st2',phase,{'predictions.csv':sub})
        validate_zip('ST2_Panel_Conditioned.zip','st2',phase)
    print(json.dumps(stats,indent=2))

if __name__=='__main__':
    run()
