"""Train-only nonlinear additive transfer curves for each source/target language pair."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix,hstack
from scipy.special import expit
from scipy.optimize import minimize,check_grad
from st2_continuous_posterior import tr,dev,allg,items,xi,lang,il,folds,subset,ci,score,lg,anchor,oof,views
from research.data import KEYS
from research.st2.model import SCENARIO,TARGET,simulate,priors,features,logistic_matrix

K=KEYS['st2']; L=len(lang)
def encode(sc,pp,pool,v):
    r=features(sc,pp,pool).reset_index(drop=True)
    x=logistic_matrix(r,lang)
    txt=r.target_language.map(il).to_numpy()
    t=pd.get_dummies(pd.Categorical(r.target_language,categories=lang),dtype=float).to_numpy()
    u=v[r.painting.map(xi)]
    base=csr_matrix(np.column_stack((np.ones(len(x)),x,.25*u,.38*t*r.spread.to_numpy()[:,None],.20*t*(r.revealed.to_numpy()[:,None]-5))))
    src=sc.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    p=src.reindex(pd.MultiIndex.from_frame(r[SCENARIO])).to_numpy()
    mask=np.isfinite(p)
    assert mask.any(1).all() and not mask[np.arange(len(r)),txt].any()
    p=np.nan_to_num(p); c=r.center.to_numpy()
    ss=(mask.sum(1)**.65)[:,None]
    z=(p-pp.reindex(lang).to_numpy())*mask*3
    i,j=np.where(mask)
    knots=(np.maximum(p-.30,0)*3,np.maximum(p-.60,0)*3)
    components=[(z/ss,.7),((z/ss)*c[:,None]*3,.36)]
    components.extend(((a*mask/ss,.33) for a in knots))
    pair=csr_matrix((len(r),0))
    if components:
        pair=hstack([csr_matrix((s*a[i,j],(i,txt[i]*L+j)),shape=(len(r),L*L)) for a,s in components],format='csr')
    # Shared nonlinear response; pair terms are shrunk toward this baseline.
    nz=np.column_stack([((a*mask)/ss).sum(1) for a in knots]+[c**2*8,c**3*16,r.spread.to_numpy()**2*8,c*r.spread.to_numpy()*8])
    linear=hstack([base,csr_matrix(nz)],format='csr')
    return r,linear,hstack([linear,pair],format='csr')

def learn(X,Y,r,strength,check=False):
    k,n=r.k.to_numpy(),r.n.to_numpy()
    # Equal weighting across target languages, preserving sampling variability.
    nk=r.groupby('target_language').n.transform('sum').to_numpy()
    w=n/nk; w/=w.sum()
    y=k/n
    def fun(b):
        s=X@b; err=expit(s)-y
        return np.sum(w*(np.logaddexp(0,s)-y*s))+.5*strength*b@b, X.T@(w*err)+strength*b
    init=np.zeros(X.shape[1])
    if check:
        rng=np.random.default_rng(417); b=rng.normal(0,.015,len(init));d=rng.normal(size=len(init));d/=np.linalg.norm(d)
        assert abs((fun(b+1e-5*d)[0]-fun(b-1e-5*d)[0])/(2e-5)-fun(b)[1]@d)<2e-7
    fit=minimize(fun,init,jac=True,method='L-BFGS-B',options={'maxiter':190,'ftol':1e-10,'gtol':1e-7})
    assert fit.success,(fit.message,fit.nit)
    return Y@fit.x

def run(fit,s,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    pp,pool=priors(fit); v=views(np.array([xi[p] for p in sorted(fit.painting.unique())]))
    r,x,z=encode(simulate(fit,8,613),pp,pool,v); q,y,a=encode(s,pp,pool,v)
    pred=q[TARGET].copy()
    for reg in (.0025,.010):
        pred[f'shared-{reg}']=learn(x,y,r,reg)
        pred[f'pair-{reg}']=learn(z,a,r,reg,check=(f==0 and reg==.0025))
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    out=t.merge(pred,on=TARGET,validate='many_to_one')
    if f is None:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        out=out.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        out=out.merge(anchor,on=K,validate='one_to_one')
        assert len(out)==2320 and out.painting.nunique()==83
    else:
        ref=oof.loc[oof.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        out=out.merge(ref,on=K+['mask'],validate='one_to_one')
    assert len(out)==len(t)
    return out

def arms(o):
    h=lg(o.anchor); d={'anchor':o.anchor}
    for reg in (.0025,.010):
        a=o[f'pair-{reg}']; c=o[f'shared-{reg}']
        for w in (.15,.30):
            d[f'offset|{reg}|{w}']=expit(h+w*(a-c))
            d[f'blend|{reg}|{w}']=expit((1-w)*h+w*a)
            d[f'control|{reg}|{w}']=expit((1-w)*h+w*c)
    return d
if __name__=='__main__':
    sc=simulate(tr,4,815); cv=[]; preds=[]
    for f,b in folds.groupby('fold'):
        hold=set(b.painting); o=run(tr.loc[~tr.painting.isin(hold)],subset(sc,hold),f=f); d=arms(o)
        cv.append({k:score(o,p) for k,p in d.items()})
        assert abs(cv[-1]['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][int(f)])<1e-8
        preds.append(o[K+['mask']].assign(fold=f,**d)); print(f,sorted(cv[-1].items(),key=lambda x:x[1])[:4],flush=True)
    av=pd.DataFrame(cv).mean()
    ks=['anchor']+[min((k for k in av.index if k.startswith(t+'|')),key=lambda k:av[k]) for t in ('blend','offset','control')]
    sel=min(ks[1:3],key=lambda k:av[k]); print('Selected before Development:',sel,{k:float(av[k]) for k in ks},flush=True)
    pd.concat(preds)[K+['mask','fold']+ks].to_csv('st2_spline_transfer_oof.csv.gz',index=False)
    o=run(tr,dev);d=arms(o);assert abs(score(o,d['anchor'])-.6926519750332601)<1e-8
    r={'cv':[{k:c[k] for k in ks} for c in cv],'cv_mean':{k:float(av[k]) for k in ks},'selected':sel,'dev':{k:score(o,d[k]) for k in ks},'dev_ci95':{k:ci(o,d[k],d['anchor']) for k in ks[1:]}}
    Path('st2_spline_transfer_result.json').write_text(json.dumps(r,indent=2))
    o[K+['k','n','source_p_positive']].assign(**{k:d[k] for k in ks[1:]}).to_csv('st2_spline_transfer_scored.csv',index=False)
    print(json.dumps(r,indent=2),flush=True)
