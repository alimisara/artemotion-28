"""Rating-difference logistic objective for rankings within unseen paintings."""
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from research.metrics import st3_scores
from research.submission import write_submission,validate_zip
from research.st3.experiments.dec16.common import load_experiment,contrast
from .nonlinear import base_setup

def pfit(X,T,e,P,t0,alpha):
    d=X.shape[1]; l=len(e.la); X1=X[T]
    K=e.K[T]; N=e.N[T]; M=len(X1)
    a=np.where(N>=5,1.,.7); raw=(N*a).sum(0)+20
    a=a*np.clip((raw.max()/raw)**.35,1.,2.)
    n=N*a;k=K*a; nt=n.sum()
    u,v=np.triu_indices(l,1)
    pL=k[:,u]*(n[:,v]-k[:,v])
    pR=k[:,v]*(n[:,u]-k[:,u])
    pSum=pL+pR
    # Balance painting contributions rather than treating all pairs as independent.
    m=np.minimum(1.,(N>=5).sum(1)/4.)
    weights=m/np.maximum(pSum.sum(1),1.)
    inds=np.flatnonzero(pSum.ravel()>0)
    paint,col=np.unravel_index(inds,pSum.shape)
    i=paint*l+u[col];j=paint*l+v[col]
    pair=(pSum.ravel()[inds]*weights[paint]); ypair=pL.ravel()[inds]*weights[paint]
    pair_scale=max(pair.sum(),1.)
    def logits(x,V):
        m=x[:l];b=x[l:l+d];B=x[l+d:].reshape(d,l)
        return m+(V@b)[:,None]+V@B*1.2
    def obj(x):
        A=x[l+d:].reshape(d,l); reg=np.r_[x[:l+d],(A@P).ravel()]*2
        z=logits(x,X1)
        L=(n*np.logaddexp(0,z)-k*z).sum()/nt+.5*(x@reg)/nt
        grad=(n*expit(z)-k)/nt
        delta=z.ravel()[i]-z.ravel()[j]
        L+=alpha*((pair*np.logaddexp(0,delta)-ypair*delta).sum()/pair_scale)
        gd=alpha*(pair*expit(delta)-ypair)/pair_scale
        grad=grad+(np.bincount(i,weights=gd,minlength=M*l)-np.bincount(j,weights=gd,minlength=M*l)).reshape(M,l)
        g=np.r_[grad.sum(0),X1.T@grad.sum(1),(X1.T@grad*1.2).ravel()]+reg/nt
        return L,g
    sol=minimize(obj,t0,jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':5e-9,'gtol':9e-7,'maxcor':6})
    return expit(logits(sol.x,X))

def run():
    e=load_experiment()
    vals=(.08,.25,.6)
    O={k:np.zeros_like(e.K) for k in vals}
    ref=np.zeros_like(e.K)
    for f in range(4):
        t=e.valid&(e.fold!=f);v=e.valid&(e.fold==f)
        X,q,t0,pr,s=base_setup(e,t)
        ref[v]=.25*s[v]+.75*q[v]
        for k in vals:
            z=pfit(X,t,e,pr,t0,k)
            O[k][v]=ref[v]+.75*(z[v]-q[v])
        print(f,"ref",float(contrast(ref[v],e.pt[v],e.N[v]>=5).mean()),"alts",{k:float(contrast(z[v].clip(1e-6,1-1e-6),e.pt[v],e.N[v]>=5).mean()) for k,z in O.items()},flush=True)
    r0=float(contrast(ref[e.valid],e.pt[e.valid],e.N[e.valid]>=5).mean())
    cand=[]
    for k in vals:
      for w in (.2,.5,1):
        z=(1-w)*ref+w*O[k]
        s=float(contrast(z[e.valid].clip(1e-6,1-1e-6),e.pt[e.valid],e.N[e.valid]>=5).mean())
        cand.append((s,k,w))
    s,k,w=max(cand)
    z=(1-w)*ref+w*O[k]
    fd=[float(contrast(z[v].clip(1e-6,1-1e-6),e.pt[v],e.N[v]>=5).mean()-contrast(ref[v],e.pt[v],e.N[v]>=5).mean()) for v in [e.valid&(e.fold==f) for f in range(4)]]
    r=dict(alpha=k,weight=w,train_ref=r0,train_new=s,fold_deltas=fd,
           train_top=sorted(cand,reverse=True)[:6])
    if s<=r0:
        r['status']='no Train improvement; Development not opened'
    else:
        X,q,t0,pr,ss=base_setup(e,e.valid)
        alt=pfit(X,e.valid,e,pr,t0,k)
        v=np.where(e.devv[e.pde],np.clip(e.anchor+.75*w*(alt[e.pde,e.lde]-q[e.pde,e.lde]),1e-6,1-1e-6),e.anchor)
        a=st3_scores(e.g.assign(p_positive=e.anchor));b=st3_scores(e.g.assign(p_positive=v))
        d=(b['by_painting']-a['by_painting']).to_numpy()
        ci=np.quantile(np.random.default_rng(8879).choice(d,(30000,len(d)),replace=True).mean(1),[.025,.975])
        r.update(dev_rows=len(e.g),eligible=len(d),baseline=float(a['contrast']),candidate=float(b['contrast']),
              baseline_loss=float(a['log_loss']),candidate_loss=float(b['log_loss']),ci95=ci.tolist())
        if b['contrast']>a['contrast']:
            p=e.out/'ST3_Development_Comparaisons_Votes.zip'
            write_submission(p,'st3',e.dv,{'predictions.csv':e.g[e.keys].assign(p_positive=v)})
            validate_zip(p,'st3',e.dv)
            with ZipFile(p) as arc:
                chk=pd.read_csv(arc.open('predictions.csv')).merge(e.g[e.keys+['k','n']],on=e.keys,validate='one_to_one')
            assert np.isclose(st3_scores(chk)['contrast'],b['contrast'],rtol=0,atol=1e-12)
            r['archive']=p.name
    (e.out/'pairwise_metrics.json').write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2),flush=True)

if __name__=="__main__":
    run()
