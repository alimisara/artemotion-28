"""ST2; painting-disjoint Train selection before scoring official Development."""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from st2_continuous_posterior import tr,dev,allg,items,xi,lang,il,folds,subset,ci,score,lg,anchor,oof,views
from research.st2.model import SCENARIO,TARGET,simulate,priors,features,logistic_matrix
from research.data import KEYS

OUT=Path('art_20261215/st2')
K=KEYS['st2']
L=len(lang)

def counts_features(fit,s,p0,pool,v,nn):
    r=features(s,p0,pool).reset_index(drop=True)
    x=logistic_matrix(r,p0.index)
    raw=s.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    raw=raw.reindex(pd.MultiIndex.from_frame(r[SCENARIO])).to_numpy()
    m=np.isfinite(raw)
    li=r.target_language.map(il).to_numpy()
    assert m.any(1).all() and not m[np.arange(len(r)),li].any()
    idx=r.painting.map(xi).to_numpy()
    # Vote quantiles and extents, neighborhood prior (Train-only), language, visual features.
    rs=raw-p0.reindex(lang).to_numpy()[None,:]
    mid=np.nanmedian(rs,axis=1)
    quant=np.nanquantile(rs,[.15,.85],axis=1).T
    rng=quant[:,1]-quant[:,0]
    conf=np.sum(np.nan_to_num(raw)>.79,axis=1)/(m.sum(1))
    ev=np.sum((np.nan_to_num(raw,nan=1)<.21),axis=1)/m.sum(1)
    z=np.c_[x, mid, quant,conf,ev,
            nn[idx,li],
            np.nanmean(np.where(m,raw-nn[idx],np.nan),axis=1),
            v[idx,:],
            v[idx,:]*r.center.to_numpy()[:,None]]
    small=np.c_[r.target_prior,r.center,r.spread,r.revealed,r.positive_share,li,mid,quant,rng,conf,ev]
    # Missingness (which source is visible) is distinguished from a neutral vote.
    big=np.c_[small,rs,nn[idx,li],np.nanmean(np.where(m,raw-nn[idx],np.nan),axis=1),v[idx,:]]
    if 'k' in r:
        assert r.k.notna().all()
    return r,x,z,small,big

def neighbor_priors(fit):
    from st2_latent_profiles import kimg
    pp=fit.pivot(index='painting',columns='language',values='k').reindex(columns=lang)
    nn=fit.pivot(index='painting',columns='language',values='n').reindex(index=pp.index,columns=lang)
    ij=np.array([xi[i] for i in pp.index])
    p=pp.fillna(0.).to_numpy();n=nn.fillna(0.).to_numpy()
    w=(kimg[:,ij]**2).astype('float64')
    w[ij,np.arange(len(ij))]=0
    prior=(p.sum(0)+1)/(n.sum(0)+2)
    return (w@p+9*prior)/(w@n+9)

def pack(a,z):
    k=a.k.to_numpy(float);n=a.n.to_numpy(float)
    freq=a.groupby('target_language').k.transform('size').to_numpy()
    adj=1/np.sqrt(freq)
    weights=np.r_[k*adj,(n-k)*adj]
    weights*=len(weights)/weights.sum()
    return np.r_[z,z],np.r_[np.ones(len(a)),np.zeros(len(a))],weights

def run(fit,s,fold=None):
    assert not (set(fit.painting)&set(s.targets.painting))
    p0,pool=priors(fit)
    vv=views(np.array([xi[p] for p in sorted(fit.painting.unique())]))
    # 8 dimensions per frozen backbone to avoid fitting 60 visual degrees on only 1k artworks.
    vv=vv[:,np.r_[0:8,20:28,40:48]]
    nn=neighbor_priors(fit)
    a,x,z,small,big=counts_features(fit,simulate(fit,7,2901),p0,pool,vv,nn)
    b,t,h,q,Q=counts_features(fit,s,p0,pool,vv,nn)
    pred=b[TARGET].copy()
    for name, j, l in [('linear-control',x,t),('linear-visual',z,h)]:
        X,y,w=pack(a,j)
        model=LogisticRegression(C=.10,max_iter=750,tol=1e-5).fit(X,y,sample_weight=w)
        pred[name]=model.predict_proba(l)[:,1]
    for name, j, l in [('tree-votes',small,q),('tree-visual',big,Q)]:
        X,y,w=pack(a,j)
        model=HistGradientBoostingClassifier(learning_rate=.08,max_iter=145, max_leaf_nodes=9,
                  min_samples_leaf=130,l2_regularization=9,early_stopping=False,max_bins=79,
                  categorical_features=[5],monotonic_cst=np.isin(np.arange(X.shape[1]),[1,4]).astype(int),random_state=25)
        model.fit(X,y,sample_weight=w)
        pred[name]=model.predict_proba(l)[:,1]
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    result=t.merge(pred,on=TARGET,validate='many_to_one')
    if fold is None:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        result=result.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        result=result.merge(anchor,on=K,validate='one_to_one')
        assert len(result)==2320 and result.painting.nunique()==83
    else:
        a0=oof.loc[oof.fold.eq(fold)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        result=result.merge(a0,on=K+['mask'],validate='one_to_one')
    assert len(result)==len(t)
    return result

def arms(o):
    z=lg(o.anchor)
    res={'anchor':o.anchor}
    for a in ('linear-visual','tree-visual','tree-votes'):
      for w in (.15,.35,.60):
        res[f'blend|{a}|{w}']=expit((1-w)*z+w*lg(o[a]))
    for a,b in [('tree-visual','tree-votes'),('linear-visual','linear-control'),('tree-visual','linear-visual')]:
      for w in (.15,.35,.60):
        res[f'offset|{a}|{b}|{w}']=expit(z+w*(lg(o[a])-lg(o[b])))
    return res

if __name__=='__main__':
    train_masks=simulate(tr,4,815)
    outs=[]; ms=[]
    for f, segment in folds.groupby('fold'):
        held=set(segment.painting); rest=tr.loc[~tr.painting.isin(held)]
        o=run(rest,subset(train_masks,held),int(f)); result=arms(o)
        out={k:score(o,p) for k,p in result.items()}
        assert np.isclose(out['anchor'],[.6081683189677297,.7000500353221498,.6336490770995477][f],atol=1e-9)
        print('fold',f, sorted(out.items(),key=lambda a:a[1])[:5],flush=True)
        outs.append(o[K+['mask']].assign(fold=f, k=o.k,n=o.n, source_p_positive=o.source_p_positive, **result)); ms.append(out)
    pd.concat(outs,ignore_index=True).to_csv(OUT/'boosted_panel_oof.csv.gz',index=False)
    M=pd.DataFrame(ms)
    select=min((c for c in M if c!='anchor'),key=lambda c:M[c].mean())
    print('Locked before Dev:',select, 'CV',M[['anchor',select]].to_dict('list'),flush=True)
    o=run(tr,dev); r=arms(o)
    ref=score(o,r['anchor']); assert abs(ref-.6926519750332601)<1e-8
    s={'selection':select,'folds':M[['anchor',select]].to_dict('list'),
       'cv_mean':M.mean().to_dict(),'dev':{'anchor':ref,select:score(o,r[select])},
       'ci':ci(o,r[select],r['anchor'])}
    o[K+['k','n','source_p_positive']].assign(anchor=o.anchor,candidate=r[select]).to_csv(OUT/'boosted_panel_dev.csv',index=False)
    (OUT/'boosted_panel_result.json').write_text(json.dumps(s,indent=2))
    print(json.dumps(s,indent=2),flush=True)
