"""Rank-aware image-only prior for ST2, updated by revealed source votes."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from st2_continuous_posterior import tr,dev,allg,items,xi,lang,il,folds,subset,ci,score,lg,anchor,oof,views
from research.st2.model import SCENARIO,TARGET,simulate
from research.data import KEYS
K=KEYS['st2']; OUT=Path('art_20261215/st2'); L=len(lang)
def optimize(fit,X,alpha,start=None):
    c=fit.pivot(index='painting',columns='language',values='k').reindex(columns=lang)
    n=fit.pivot(index='painting',columns='language',values='n').reindex(index=c.index,columns=lang)
    c,n=c.fillna(0).to_numpy(),n.fillna(0).to_numpy()
    a=X[[xi[p] for p in sorted(fit.painting.unique())]]
    assert len(a)==len(c)
    mask=n>0; mx=np.maximum(1,mask.sum(1,keepdims=True))
    y=c/np.maximum(n,1); yc=mask*(y-y.sum(1,keepdims=True)/mx)
    yy=np.square(yc).sum(1); is_good=(mx.ravel()>=3)&(yy>1e-10)
    nsum=n.sum(); num=is_good.sum()
    D=a.shape[1]
    def fun(w):
        base=w[:L]
        x=a@w[L:L+D]
        q=a@w[L+D:].reshape(D,L)+x[:,None]+base[None,:]
        p=expit(q)
        loss=(n*np.logaddexp(0,q)-c*q).sum()/nsum
        grad=(n*p-c)/nsum
        if alpha>0:
            pc=(p*mask); pc=mask*(p-pc.sum(1,keepdims=True)/mx)
            pp=np.square(pc).sum(1)+1e-4
            den=np.sqrt(yy*pp).clip(1e-10)
            corr=(pc*yc).sum(1)/den
            loss-=alpha*corr[is_good].mean()
            grad-=alpha*(yc/den[:,None]-pc*(corr/pp)[:,None])*is_good[:,None]*p*(1-p)/num
        coef=np.r_[np.full(L,.003),np.full(D,.12),np.full(D*L,.24)]
        loss+=.5*(coef*w*w).sum()
        der=np.r_[grad.sum(0),a.T@grad.sum(1),(a.T@grad).ravel()]+coef*w
        return loss,der
    init=np.r_[lg((c.sum(0)+1)/(n.sum(0)+2)),np.zeros(D*(1+L))] if start is None else start
    if start is None and alpha>0: raise ValueError('Start from the calibrated fit')
    res=minimize(fun,init,method='L-BFGS-B',jac=True,options={'maxiter':170,'gtol':2e-7,'ftol':1e-9})
    assert res.success,(alpha,res.message)
    w=res.x
    return X@w[L+D:].reshape(D,L)+(X@w[L:L+D])[:,None]+w[:L],w
def run(fit,s,fold=None):
    assert not set(fit.painting)&set(s.targets.painting)
    X=views(np.array([xi[p] for p in sorted(fit.painting.unique())]))
    X=X[:,np.r_[0:18,20:38,40:58]]
    base,w=optimize(fit,X,0.0)
    qs={0.:base,.045:optimize(fit,X,.045,w)[0],.095:optimize(fit,X,.095,w)[0]}
    v=s.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    y=v.to_numpy(); m=np.isfinite(y); y=np.nan_to_num(y)
    ip=np.array([xi[p] for p,h in v.index]); rec=s.targets[TARGET].copy()
    jj=v.index.get_indexer(pd.MultiIndex.from_frame(rec[SCENARIO]))
    kk=rec.target_language.map(il).to_numpy()
    assert (jj>=0).all() and not m[jj,kk].any()
    for a,z in qs.items():
      u=z[ip]
      for strength in (.32,1.20):
        q=np.zeros(len(ip))
        # A single shared painting-level correction learned from revealed source votes.
        for _ in range(15):
            p=expit(u+q[:,None])
            grad=((p-y)*m).sum(1)+strength*q
            h=(p*(1-p)*m).sum(1)+strength
            q-=np.clip(grad/h,-.8,.8)
        rec[f'q|{a}|{strength}']=u[jj,kk]+q[jj]
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    o=t.merge(rec,on=TARGET,validate='many_to_one')
    if fold is None:
        g=allg.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(g[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor,on=K,validate='one_to_one')
        assert len(o)==2320 and o.painting.nunique()==83
    else:
        ao=oof.loc[oof.fold.eq(fold)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        o=o.merge(ao,on=K+['mask'],validate='one_to_one')
    assert len(o)==len(t)
    return o
def arms(o):
    a=lg(o.anchor); ans={'anchor':o.anchor}
    for nc in (.32,1.2):
        b=o[f'q|0.0|{nc}']
        for f in (.045,.095):
            s=o[f'q|{f}|{nc}']
            for w in (.15,.35,.60):
                ans[f'offset|{f}|{nc}|{w}']=expit(a+w*(s-b))
                ans[f'blend|{f}|{nc}|{w}']=expit((1-w)*a+w*s)
    return ans
if __name__=='__main__':
    sc=simulate(tr,4,815); cv=[]
    for f,b in folds.groupby('fold'):
        h=set(b.painting); z=run(tr.loc[~tr.painting.isin(h)],subset(sc,h),f)
        r={k:score(z,x) for k,x in arms(z).items()}
        assert np.isclose(r['anchor'],[.6081683189677297,.7000500353221498,.6336490770995477][f],atol=1e-9)
        print(f,sorted(r.items(),key=lambda x:x[1])[:4],flush=True);cv.append(r)
    a=pd.DataFrame(cv); m=a.mean()
    sel=min((x for x in m.index if x!='anchor'),key=lambda x:m[x])
    print('Locked before Development:',sel,m[sel],flush=True)
    z=run(tr,dev);r=arms(z); assert abs(score(z,r['anchor'])-.6926519750332601)<1e-8
    res={'selection':sel,'folds':a[['anchor',sel]].to_dict('list'),'cv_mean':m.to_dict(),'dev':{k:score(z,r[k]) for k in ('anchor',sel)},'ci':ci(z,r[sel],r['anchor'])}
    z[K+['k','n','source_p_positive']].assign(anchor=z.anchor,candidate=r[sel]).to_csv(OUT/'cultural_dev.csv',index=False)
    (OUT/'cultural_result.json').write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2),flush=True)
