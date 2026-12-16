"""Nested latent-profile and reliability-gated calibration on the ST3 incumbent."""
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logit
from research.metrics import st3_scores
from research.submission import write_submission,validate_zip
from research.st3.experiments.dec16.common import load_experiment,contrast
from .calibration import forecasts,train_cal,correction,split

# Exact December 16 incumbent hyperparameters, frozen before comparison.
INCUMBENT_ALPHA=1.5
INCUMBENT_RIDGE=.35
INCUMBENT_WEIGHT=.5

def correct_incumbent(P,coeff):
    return (P+INCUMBENT_WEIGHT*correction(P,coeff)).clip(.001,.999)

def fit_basis(P):
    raw=logit(P); raw-=raw.mean(1,keepdims=True)
    mu=raw.mean(0)
    _,sv,v=np.linalg.svd(raw-mu,full_matrices=False)
    return mu,v[:4].T,np.maximum(sv[:4]/len(P)**.5,.05)

def basis(P,old,params,kind):
    z=logit(P); centered=z-z.mean(1,keepdims=True)
    mu,V,scale=params
    H=np.clip((centered-mu)@V/scale,-3.,3.)
    d=old-P
    gate=np.column_stack([np.ones(len(P)),(P.mean(1)-.5)*3,
                          (P.std(1)-.10)*6, (np.abs(P.mean(1)-.5)-.15)*6])
    # A global reliability gate and an optional culture-specific latent shift.
    U=d[:,:,None]*gate[:,None,:]*5
    if kind=="gate":
        return U
    latent=np.broadcast_to(H[:,None,:],(*P.shape,H.shape[1]))
    if kind=="latent":
        return latent
    return np.concatenate([U,latent],axis=2)

def train_increment(P,old,K,N,kind,reg,alpha=1.25):
    params=fit_basis(P)
    F=basis(P,old,params,kind)
    mask=N>=5
    n=mask.sum(1,keepdims=True)
    y=K/np.maximum(N,1)
    yc=(y-(y*mask).sum(1,keepdims=True)/np.maximum(n,1))*mask
    dy=(yc*yc).sum(1)
    elig=(n.ravel()>=3)&(dy>1e-12)
    compare=elig[:,None]
    z0=logit(old)
    kk=K*mask;nn=N*mask;nt=nn.sum()
    L,D=P.shape[1],F.shape[2]
    # Sharing a global component prevents target-language rates from drifting.
    def fn(t):
        shared=t[:D];local=t[D:].reshape(L,D)
        w=shared+.5*local
        z=z0+(F*w[None,:,:]).sum(2)
        q=expit(z)
        ce=(nn*np.logaddexp(0,z)-kk*z).sum()/nt
        gr=(nn*q-kk)/nt
        q0=(q-(q*mask).sum(1,keepdims=True)/np.maximum(n,1))*mask
        dx=(q0*q0).sum(1)+1e-4
        den=np.sqrt(np.maximum(1e-15,dx*dy))
        cor=(q0*yc).sum(1)/den
        dg=yc/den[:,None]-cor[:,None]*q0/dx[:,None]
        gr-=alpha*(compare*dg*q*(1-q))/elig.sum()
        pen=np.r_[shared,local.ravel()/L]*reg
        s=(gr[:,:,None]*F).sum(0)
        grad=np.r_[s.sum(0),.5*s.ravel()]+pen
        return ce-alpha*cor[elig].mean()+.5*(t@pen),grad
    sol=minimize(fn,np.zeros(D*(L+1)),jac=True,method='L-BFGS-B',
                 options={'maxiter':100,'ftol':2e-9,'gtol':7e-7})
    t=sol.x
    return params,t[:D]+.5*t[D:].reshape(L,D)
def apply_increment(P,old,pars,kind):
    z=logit(old)+(basis(P,old,pars[0],kind)*pars[1][None,:,:]).sum(2)
    return expit(z)-old

def run():
    e=load_experiment()
    opts=[('gate',.35),('latent',.25),('latent',.8),('joint',.5)]
    O={o:np.zeros_like(e.K) for o in opts};ref=np.zeros_like(e.K);old=np.zeros_like(e.K)
    for f in range(4):
        t=e.valid&(e.fold!=f);v=e.valid&(e.fold==f)
        a,b=split(t,4210+f)
        q=np.zeros_like(e.K)
        q[a]=forecasts(e,b)[a];q[b]=forecasts(e,a)[b]
        ref[v]=forecasts(e,t)[v]
        inc=train_cal(q[t],e.K[t],e.N[t],INCUMBENT_ALPHA,INCUMBENT_RIDGE)
        old[v]=correct_incumbent(ref[v],inc)
        qt=correct_incumbent(q[t],inc)
        for kind,reg in opts:
            inc2=train_increment(q[t],qt,e.K[t],e.N[t],kind,reg)
            O[kind,reg][v]=apply_increment(ref[v],old[v],inc2,kind)
        print(f,'reference',float(contrast(old[v],e.pt[v],e.N[v]>=5).mean()),
            'alternatives',{key:float(contrast((old[v]+r[v]).clip(.001,.999),e.pt[v],e.N[v]>=5).mean()) for key,r in O.items()},flush=True)
    r0=float(contrast(old[e.valid],e.pt[e.valid],e.N[e.valid]>=5).mean())
    cand=[]
    for k in opts:
      for w in (.2,.4,.65,1.):
        z=(old+w*O[k]).clip(.001,.999)
        sc=float(contrast(z[e.valid],e.pt[e.valid],e.N[e.valid]>=5).mean())
        cand.append((sc,k,w))
    sc,k,w=max(cand);kind,reg=k;z=(old+w*O[k]).clip(.001,.999)
    fd=[float(contrast(z[v],e.pt[v],e.N[v]>=5).mean()-contrast(old[v],e.pt[v],e.N[v]>=5).mean()) for v in [e.valid&(e.fold==f) for f in range(4)]]
    r=dict(family=kind,ridge=reg,blend=w,train_ref=r0,train_new=sc,fold_deltas=fd,train_top=sorted(cand,reverse=True)[:6])
    if sc<=r0:
        r['status']='no Train improvement; Development not opened'
    else:
        inc=train_cal(ref[e.valid],e.K[e.valid],e.N[e.valid],INCUMBENT_ALPHA,INCUMBENT_RIDGE)
        inc2=train_increment(ref[e.valid],correct_incumbent(ref[e.valid],inc),e.K[e.valid],e.N[e.valid],kind,reg)
        v=forecasts(e,e.valid)
        delta=apply_increment(v,correct_incumbent(v,inc),inc2,kind)[e.pde,e.lde]
        p=np.where(e.devv[e.pde],np.clip(e.anchor+w*delta,1e-6,1-1e-6),e.anchor)
        a=st3_scores(e.g.assign(p_positive=e.anchor));b=st3_scores(e.g.assign(p_positive=p))
        d=(b['by_painting']-a['by_painting']).to_numpy()
        ci=np.quantile(np.random.default_rng(623).choice(d,(30000,len(d)),replace=True).mean(1),[.025,.975])
        r.update(dev_rows=len(e.g),eligible=len(d),baseline=float(a['contrast']),candidate=float(b['contrast']),
               baseline_loss=float(a['log_loss']),candidate_loss=float(b['log_loss']),ci95=ci.tolist())
        if b['contrast']>a['contrast']:
            f=e.out/'ST3_Development_Calibration_Latente.zip'
            write_submission(f,'st3',e.dv,{'predictions.csv':e.g[e.keys].assign(p_positive=p)})
            validate_zip(f,'st3',e.dv)
            with ZipFile(f) as arc:
                chk=pd.read_csv(arc.open('predictions.csv')).merge(e.g[e.keys+['k','n']],on=e.keys,validate='one_to_one')
            assert np.isclose(st3_scores(chk)['contrast'],b['contrast'],rtol=0,atol=1e-12)
            r['archive']=f.name
    (e.out/'latent_metrics.json').write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2),flush=True)
if __name__=='__main__':
    run()
