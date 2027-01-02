"""Image-gated finite mixture of language-specific binomial probabilities.
Fits eligible Train painting-language vote counts, holding out whole paintings.
All parameters are estimated from Train counts; source denominators at inference
are marginalized using the empirical Train distribution for that language.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp, gammaln
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from research.st2.model import simulate, from_phase, SCENARIO as S, TARGET as T
from research.data import KEYS
from research.submission import validate_zip, write_submission
from research.metrics import st2_scores

K=KEYS['st2']
G='tables/multilingual/dataset_eligible_group_votes.csv'
F='tables/multilingual/dataset_painting_fold_assignments.csv'
BANK='results/st2-visual-ablation/openclip_embeddings.npz'
OUT=Path('trial/latent_classes')
M=8
NITER=50
RIDGE=.018
PSEUDO=10.
def votes():
    return pd.read_csv(G).query("split == 'train'").copy()

def select(s, ids):
    return type(s)(s.sources[s.sources.painting.isin(ids)],s.targets[s.targets.painting.isin(ids)],s.triples)

def visual(fit,query,bank):
    with np.load(bank,allow_pickle=False) as d:
        ix=pd.Index(d['paintings']); x=d['x'].astype(float); c=d['semantic'].astype(float)
    assert ix.is_unique and np.isfinite(x).all() and np.isfinite(c).all()
    i,j=ix.get_indexer(fit),ix.get_indexer(query)
    assert min(i)>=0 and min(j)>=0
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    p=PCA(n_components=20,whiten=True,random_state=42,svd_solver='randomized').fit(x[i])
    mu,sd=c[i].mean(0),c[i].std(0).clip(.001,None)
    z=np.column_stack([p.transform(x[i]),(c[i]-mu)/sd]).clip(-5,5)
    q=np.column_stack([p.transform(x[j]),(c[j]-mu)/sd]).clip(-5,5)
    return np.c_[np.ones(len(z)),z],np.c_[np.ones(len(q)),q]

def fit_em(k,n,X,prior):
    P,L=k.shape
    rng=np.random.default_rng(42)
    p=expit(logit(prior)[None,:]+np.linspace(-2.4,2.4,M)[:,None]+rng.normal(0,.25,(M,L)))
    W=np.zeros((X.shape[1],M))
    reg=np.full_like(W,RIDGE); reg[0]=.001
    pk=prior[None,:]*PSEUDO; pn=PSEUDO
    def gate(w):
        z=X@w.reshape(W.shape)
        return z-logsumexp(z,axis=1,keepdims=True)
    def objective():
        ll=k@np.log(p).T+(n-k)@np.log1p(-p).T
        z=gate(W.ravel())+ll
        norm=logsumexp(z,axis=1,keepdims=True)
        penalty=np.sum(reg*W*W)/2
        pseudo=-np.sum(pk*np.log(p)+(pn-pk)*np.log1p(-p))/P
        return float(norm.mean()-penalty-pseudo),np.exp(z-norm)
    history=[]
    for step in range(NITER):
        old,r=objective()
        p=(r.T@k+pk)/(r.T@n+pn)
        def fun(w):
            logg=gate(w); a=w.reshape(W.shape)
            return -np.sum(r*logg)/P+.5*np.sum(reg*a*a),(X.T@(np.exp(logg)-r)/P+reg*a).ravel()
        o=minimize(fun,W.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-11,'gtol':1e-7})
        assert o.success, o.message
        W=o.x.reshape(W.shape)
        now,_=objective()
        assert now>=old-1e-7,(step,old,now)
        history.append(now)
        if now-old<1e-7: break
    return p,W,{'iterations':len(history),'penalized_log_likelihood':history[-1],'min_step':float(np.min(np.diff(history))) if len(history)>1 else 0.0,'mixture_weight_min':float(np.exp(gate(W.ravel())).mean(0).min())}

def denominator_model(fit,langs):
    ns=np.arange(5,int(fit.n.max())+1)
    c=pd.crosstab(fit.language,fit.n).reindex(index=langs,columns=ns,fill_value=0).to_numpy(float)+.5
    return ns,c/c.sum(1,keepdims=True)

def source_likelihood(p,src,langs,ns,dist):
    # A published share identifies a subset of compatible (k,n) counts, not
    # necessarily a unique n. Marginalize this observation over estimated n.
    lang=langs.get_indexer(src.source_language)
    assert min(lang)>=0
    x=src.source_p_positive.to_numpy(float)
    v=x[:,None]*ns[None,:]
    kk=np.rint(v)
    ok=np.abs(v-kk)<=np.maximum(ns[None,:]*1.5e-6,1e-8)
    pp=p[:,lang].T
    logp=np.log(pp)[:,:,None]; logq=np.log1p(-pp)[:,:,None]
    logbin=gammaln(ns[None,:]+1)-gammaln(kk+1)-gammaln(ns[None,:]-kk+1)
    lik=logbin[:,None,:]+logp*kk[:,None,:]+logq*(ns[None,None,:]-kk[:,None,:])+np.log(dist[lang])[:,None,:]
    lik=np.where(ok[:,None,:],lik,-np.inf)
    # A future phase can have a denominator absent from fitting data. The
    # fallback treats its share as a fractional count of five, not a gold n.
    none=~ok.any(1)
    lik[none]=np.log(dist[lang[none]])[:,None,:]+5*x[none,None,None]*logp[none]+5*(1-x[none,None,None])*logq[none]
    return logsumexp(lik,axis=2),int(none.sum())

def predict(fit,q,bank):
    assert set(fit.painting).isdisjoint(q.targets.painting)
    langs=pd.Index(sorted(fit.language.unique()))
    ids=pd.Index(sorted(fit.painting.unique())); query=pd.Index(sorted(q.targets.painting.unique()))
    n=fit.pivot(index='painting',columns='language',values='n').reindex(index=ids,columns=langs).fillna(0).to_numpy()
    k=fit.pivot(index='painting',columns='language',values='k').reindex(index=ids,columns=langs).fillna(0).to_numpy()
    prior=(k.sum(0)+3.5)/(n.sum(0)+5)
    a,b=visual(ids,query,bank)
    ns,dist=denominator_model(fit,langs)
    t=q.targets[T].copy().reset_index(drop=True)
    idx=pd.MultiIndex.from_frame(t[S].drop_duplicates().sort_values(S))
    row=idx.get_indexer(pd.MultiIndex.from_frame(t[S])); col=langs.get_indexer(t.target_language)
    src=q.sources.copy().reset_index(drop=True)
    si=idx.get_indexer(pd.MultiIndex.from_frame(src[S]))
    image=query.get_indexer(idx.get_level_values('painting'))
    assert min(row)>=0 and min(col)>=0 and min(si)>=0 and min(image)>=0
    assert not src.merge(t,left_on=S+['source_language'],right_on=T).shape[0]
    out={}; stats={}
    for arm,X,Y in [('panel',a[:,:1],b[:,:1]),('visual',a,b)]:
        p,W,diag=fit_em(k,n,X,prior)
        lp=Y[image]@W
        ll,none=source_likelihood(p,src,langs,ns,dist)
        np.add.at(lp,si,ll)
        posterior=np.exp(lp-logsumexp(lp,axis=1,keepdims=True))
        out[arm]=(posterior@p)[row,col].clip(.01,.99)
        stats[arm]={**diag,'source_denominator_fallbacks':none}
    return t,out,stats

def cv(bank):
    from dot_cv import prepare
    from refine import adjust
    ref=prepare(); g=votes(); folds=pd.read_csv(F)
    ref['reference']=expit(adjust(ref.f_scale.to_numpy(),.5,1,.5)+.2*np.tanh(ref.f_surprise.to_numpy())*ref.f_prior.to_numpy()).clip(.01,.99)
    masks=simulate(g,4,815)
    results=[]
    for f in range(3):
        hold=set(folds.loc[folds.fold.eq(f),'painting']); fit=g[~g.painting.isin(hold)]
        t,p,diag=predict(fit,select(masks,hold),bank)
        d=ref[ref.fold.eq(f)].merge(t.assign(**p),on=T,validate='many_to_one')
        assert len(d)==len(ref[ref.fold.eq(f)])
        y=d.k/d.n
        def loss(p):
            p=np.asarray(p).clip(.01,.99)
            return float(-d.w@(y*np.log2(p)+(1-y)*np.log2(1-p)))
        r={'fold':f,'paintings':int(d.painting.nunique()),'reference':loss(d.reference),'panel':loss(d.panel),'visual':loss(d.visual),'blend':loss(.8*d.reference+.2*d.visual),'offset':loss(expit(logit(d.reference)+.2*(logit(d.visual)-logit(d.panel)))),'fit':diag}
        print(json.dumps(r),flush=True);results.append(r)
    mean={key:float(np.mean([r[key] for r in results])) for key in ('reference','panel','visual','blend','offset')}
    assert abs(mean['reference']-.6456085250591584)<1e-10
    candidates=[a for a in ('visual','blend','offset') if all(r[a]<r['reference'] for r in results)]
    selected=min(candidates,key=mean.get) if candidates else None
    report={'components':M,'max_em_steps':NITER,'ridge':RIDGE,'language_pseudo_votes':PSEUDO,'folds':results,'mean':mean,'selected':selected}
    (OUT/'train.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(mean), 'selected', selected)

def development(bank):
    from dot_cv import design
    from refine import adjust
    locked=json.loads((OUT/'train.json').read_text())['selected']
    if locked is None: raise ValueError('No Train-approved candidate')
    phase=pd.read_csv('phase_inputs/dev/st2_test.csv'); q=from_phase(phase); g=votes()
    t,p,_=predict(g,q,bank)
    d=phase.merge(t.assign(**p).drop(columns='mask'),on=['painting','target_language'],validate='many_to_one')
    base=Path('research/st2/experiments/2026-12-16/oof-calibration/base69175.zip')
    validate_zip(base,'st2',phase)
    d=d.merge(pd.read_csv(base),on=K,validate='one_to_one').assign(mask=0)
    x=design(d,g)
    r=expit(adjust(x.scale.to_numpy(),.5,1,.5)+.2*np.tanh(x.surprise.to_numpy())*x.prior.to_numpy()).clip(.01,.99)
    out={'visual':d.visual.to_numpy(),'blend':.8*r+.2*d.visual.to_numpy(),'offset':expit(logit(r)+.2*(logit(d.visual)-logit(d.panel)))}
    p=np.asarray(out[locked]).clip(.01,.99)
    path=OUT/'ST2_Conditional_Mixture.zip'
    write_submission(path,'st2',phase,{'predictions.csv':d[K].assign(p_positive=p)})
    validate_zip(path,'st2',phase)
    scored=phase.merge(pd.read_csv(path),on=K,validate='one_to_one')
    gold=pd.read_csv(G).query("split == 'val'").rename(columns={'language':'target_language'})
    scored=scored.merge(gold[['painting','target_language','k','n']],validate='many_to_one')
    assert len(scored)==2320 and scored.painting.nunique()==83 and scored.target_language.nunique()==21
    metrics=st2_scores(scored); metrics.pop('by_target')
    metrics['selected']=locked
    (OUT/'dev.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(metrics)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['cv','development']);ap.add_argument('--bank',default=BANK)
    args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.mode=='cv': cv(args.bank)
    else: development(args.bank)
