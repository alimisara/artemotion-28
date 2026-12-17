"""Nested Train-only, culture-specific nonlinear probability calibration."""
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logit
from research.metrics import st3_scores
from research.submission import write_submission,validate_zip
from research.st3.experiments.dec16.common import load_experiment,contrast
from .nonlinear import base_setup

def forecasts(e,T):
    _,q,_,_,s=base_setup(e,T)
    return (.75*q+.25*s).clip(.001,.999)

def basis(P):
    mu=P.mean(1,keepdims=True)
    std=P.std(1,keepdims=True)
    Z=logit(P)
    return np.stack([np.ones_like(P),2.*(mu-.5)+np.zeros_like(P),2.*(mu-.5)**2+np.zeros_like(P),
                     np.clip(Z,-3,3),2.*std+np.zeros_like(P)],axis=2)

def train_cal(P,K,N,alpha,reg):
    nobs=N>=5
    y=K/np.maximum(N,1)
    n=nobs.sum(1,keepdims=True)
    yc=(y-(y*nobs).sum(1,keepdims=True)/np.maximum(n,1))*nobs
    yn=(yc*yc).sum(1)
    elig=(n.ravel()>=3)&(yn>1e-12)
    R=K*nobs; NN=N*nobs
    l=P.shape[1]
    zz=logit(P); vals=basis(P)
    def fun(x):
        vv=x.reshape(l,-1)
        z=zz+(vals*vv[None,:,:]).sum(2)
        q=expit(z)
        ce=(np.logaddexp(0,z)*NN-R*z).sum()/NN.sum()
        gr=(q*NN-R)/NN.sum()
        RQ=(q-(q*nobs).sum(1,keepdims=True)/np.maximum(n,1))*nobs
        qq=(RQ*RQ).sum(1)
        dd=np.sqrt(np.maximum(1e-15,yn*(qq+1e-4)))
        vv=(yc*RQ).sum(1)/dd
        use=elig[:,None]
        dr=yc/dd[:,None]-vv[:,None]*RQ/(qq[:,None]+1e-4)
        gr-=alpha*use*dr*q*(1-q)/elig.sum()
        penalty=np.ones_like(x)
        val=ce-alpha*vv[elig].mean()+.5*reg*(x@x)/l
        grad=(gr[:,:,None]*vals).sum(0).ravel()+reg*x/l
        return val,grad
    model=minimize(fun,np.zeros(l*vals.shape[2]),jac=True,method='L-BFGS-B',
              options={'maxiter':100,'ftol':2e-9,'gtol':5e-7})
    return model.x.reshape(l,-1)

def correction(P,w):
    q=expit(logit(P)+(basis(P)*w[None,:,:]).sum(2))
    return q-P

def split(T,seed):
    i=np.flatnonzero(T)
    rng=np.random.default_rng(seed)
    labels=rng.permutation(i)
    v=np.zeros(len(T),bool)
    v[labels[::2]]=True
    return T&~v,v

def run():
    e=load_experiment()
    opts=[(.25,.15),(.75,.25),(1.5,.35),(2.,1.)]
    ps={x:np.zeros_like(e.K) for x in opts};ref=np.zeros_like(e.K)
    for f in range(4):
        T=e.valid&(e.fold!=f);V=e.valid&(e.fold==f)
        a,b=split(T,4210+f)
        q=np.zeros_like(e.K)
        q[a]=forecasts(e,b)[a]
        q[b]=forecasts(e,a)[b]
        ref[V]=forecasts(e,T)[V]
        for alpha,reg in opts:
            w=train_cal(q[T],e.K[T],e.N[T],alpha,reg)
            ps[alpha,reg][V]=ref[V]+correction(ref[V],w)
        print(f,"ref",float(contrast(ref[V],e.pt[V],e.N[V]>=5).mean()),"alternatives",
              {k:float(contrast(v[V],e.pt[V],e.N[V]>=5).mean()) for k,v in ps.items()},flush=True)
    choices=[]
    r0=float(contrast(ref[e.valid],e.pt[e.valid],e.N[e.valid]>=5).mean())
    for k in opts:
      for w in (.25,.5,1):
        al=ref+w*(ps[k]-ref)
        choices.append((float(contrast(al[e.valid],e.pt[e.valid],e.N[e.valid]>=5).mean()),k,w))
    s,k,w=max(choices);al=ref+w*(ps[k]-ref)
    fd=[float(contrast(al[v],e.pt[v],e.N[v]>=5).mean()-contrast(ref[v],e.pt[v],e.N[v]>=5).mean()) for v in [e.valid&(e.fold==f) for f in range(4)]]
    r=dict(alpha=k[0],ridge=k[1],weight=w,train_ref=r0,train_new=s,fold_deltas=fd,train_top=sorted(choices,reverse=True)[:6])
    if s<=r0:
        r['status']='no Train improvement; Development not opened'
    else:
        # Outer predictions here are out-of-fold for every official Train painting.
        coef=train_cal(ref[e.valid],e.K[e.valid],e.N[e.valid],*k)
        v=forecasts(e,e.valid)
        pred=np.where(e.devv[e.pde],np.clip(e.anchor+w*correction(v,coef)[e.pde,e.lde],1e-6,1-1e-6),e.anchor)
        a=st3_scores(e.g.assign(p_positive=e.anchor));b=st3_scores(e.g.assign(p_positive=pred))
        d=(b['by_painting']-a['by_painting']).to_numpy()
        ci=np.quantile(np.random.default_rng(6722).choice(d,(30000,len(d)),replace=True).mean(1),[.025,.975])
        r.update(dev_rows=len(e.g),eligible=len(d),baseline=float(a['contrast']),candidate=float(b['contrast']),
              baseline_loss=float(a['log_loss']),candidate_loss=float(b['log_loss']),ci95=ci.tolist())
        if b['contrast']>a['contrast']:
            p=e.out/'ST3_Development_Calibration_Culturelle.zip'
            write_submission(p,'st3',e.dv,{'predictions.csv':e.g[e.keys].assign(p_positive=pred)})
            validate_zip(p,'st3',e.dv)
            with ZipFile(p) as arc:
                chk=pd.read_csv(arc.open('predictions.csv')).merge(e.g[e.keys+['k','n']],on=e.keys,validate='one_to_one')
            assert np.isclose(st3_scores(chk)['contrast'],b['contrast'],rtol=0,atol=1e-12)
            r['archive']=p.name
    (e.out/'calibration_metrics.json').write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2),flush=True)

if __name__=="__main__":
    run()
