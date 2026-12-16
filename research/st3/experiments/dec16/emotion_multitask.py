"""Eight-emotion supervision, inference still only pixels and requested language."""
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from research.metrics import st3_scores
from research.submission import write_submission, validate_zip
from .common import load_experiment, contrast, covariance, fit, fit2

def main():
    e = load_experiment()
    root = e.root
    repo = e.repo
    out = e.out
    keys = e.keys
    ann = e.ann
    K = e.K
    N = e.N
    F = e.F
    la = e.la
    pa = e.pa
    dv = e.dv
    g = e.g
    anchor = e.anchor
    valid = e.valid
    devv = e.devv
    fold = e.fold
    pde = e.pde
    lde = e.lde
    pt = e.pt
    from sklearn.utils.extmath import randomized_svd
    from scipy.special import logsumexp
    from research.data import POSITIVE, NEGATIVE
    cats=pd.Index(sorted(POSITIVE|NEGATIVE))
    pm=cats.isin(POSITIVE)
    raw=ann[(ann.split=='train')&ann.emotion.isin(cats)]
    I=pa.get_indexer(raw.painting);J=la.get_indexer(raw.language);C=cats.get_indexer(raw.emotion)
    assert min(I)>=0 and min(J)>=0 and min(C)>=0
    R=np.zeros((len(pa),len(la),len(cats)))
    np.add.at(R,(I,J,C),1)
    assert np.array_equal(R.sum(2),N) and np.array_equal(R[:,:,pm].sum(2),K)

    def fit8(XX,T,H):
        d=64; L=len(la); E=len(cats)
        # Unsup image projection fitted strictly within each training fold.
        x=XX[T]-XX[T].mean(0); y=XX[H]-XX[T].mean(0)
        _,sv,e=randomized_svd(x,n_components=d,n_iter=3,random_state=42)
        S=np.sqrt(len(x))/np.maximum(sv,np.median(sv)*.45)
        x=np.ascontiguousarray((x@e.T*S)/np.sqrt(d))
        y=np.ascontiguousarray((y@e.T*S)/np.sqrt(d))
        n=N[T]
        w=np.where(n>=5,1.,.7)
        cnt=(n*w).sum(0)+20
        w*=np.clip((cnt.max()/cnt)**.35,1,2)
        tg=w[:,:,None]*R[T]; nr=tg.sum(2,keepdims=True); nt=nr.sum()
        def unpack(t):
            return t[:L*E].reshape(L,E), t[L*E:L*E+d*E].reshape(d,E),t[L*E+d*E:].reshape(d,L*E)
        diag=np.ones(L*E+d*E+d*L*E)
        diag[L*E:L*E+d*E]=.3
        def logits(t,V):
            a,b,c=unpack(t)
            return a[None,:,:]+(V@b)[:,None,:]+(V@c).reshape(len(V),L,E)
        def fun(t):
            z=logits(t,x); lse=logsumexp(z,axis=2,keepdims=True)
            p=np.exp(z-lse)
            g=p*nr-tg
            grad=np.r_[g.sum(0).ravel(),(x.T@g.sum(1)).ravel(),(x.T@g.reshape(len(g),L*E)).ravel()]
            reg=diag*t*4
            loss=(lse*nr-z*tg).sum()
            return (loss+.5*(t@reg))/nt,(grad+reg)/nt
        init=np.zeros(len(diag)); init[:L*E]=np.log(tg.sum(0)+1).ravel()
        sol=minimize(fun,init,jac=True,method='L-BFGS-B',options={'maxiter':120,'ftol':4e-9,'gtol':2e-7,'maxcor':6})
        z=logits(sol.x,y)
        return np.exp(z-logsumexp(z,axis=2,keepdims=True))[:,:,pm].sum(2)
    B=F['multi']; Z=np.zeros_like(K); prior=np.zeros_like(K)
    for f in range(4):
        t=valid&(fold!=f);h=valid&(fold==f)
        q=fit2(B[t],B[h],K[t],N[t])[0]
        s=fit(F['sig'][t],F['sig'][h],K[t],N[t],.3, 1., 1., 0., 0.)
        prior[h]=.25*s+.75*q
        Z[h]=fit8(B,t,h)
        print(f,'prior',float(contrast(prior[h],pt[h],N[h]>=5).mean()),'eight',float(contrast(Z[h],pt[h],N[h]>=5).mean()),flush=True)
    cand=[]
    for w in (.1,.2,.35,.5,.75):
      p=(1-w)*prior+w*Z
      cand.append((float(contrast(p[valid],pt[valid],N[valid]>=5).mean()),w))
    old=float(contrast(prior[valid],pt[valid],N[valid]>=5).mean())
    new,w=max(cand); p=(1-w)*prior+w*Z
    fd=[float(contrast(p[v],pt[v],N[v]>=5).mean()-contrast(prior[v],pt[v],N[v]>=5).mean()) for v in [valid&(fold==f) for f in range(4)]]
    r=dict(weight=w,baseline_oof=old,new_oof=new,fold_deltas=fd,train_top=sorted(cand,reverse=True))
    if new<=old:
      r['status']='not selected on Train'
    else:
      u=fit2(B[valid],B,K[valid],N[valid])[0]
      s=fit(F['sig'][valid],F['sig'],K[valid],N[valid],.3, 1., 1., 0., 0.)
      u=.25*s+.75*u
      z=np.zeros_like(K);z[devv]=fit8(B,valid,devv)
      q=np.where(devv[pde],np.clip(anchor+w*(z[pde,lde]-u[pde,lde]),1e-6,1-1e-6),anchor)
      a=st3_scores(g.assign(p_positive=anchor));b=st3_scores(g.assign(p_positive=q))
      d=(b['by_painting']-a['by_painting']).to_numpy()
      ci=np.quantile(np.random.default_rng(514).choice(d,(30000,len(d)),replace=True).mean(1),[.025,.975])
      r.update(dev_rows=len(g),dev_paintings=g.painting.nunique(),eligible=len(d),
             baseline_contrast=float(a['contrast']),candidate_contrast=float(b['contrast']),
             baseline_loss=float(a['log_loss']),candidate_loss=float(b['log_loss']),bootstrap95=ci.tolist())
      if b['contrast']>a['contrast']:
        arc=out/'ST3_Development_Huit_Emotions.zip'
        write_submission(arc,'st3',dv,{'predictions.csv':g[keys].assign(p_positive=q)})
        validate_zip(arc,'st3',dv)
        with ZipFile(arc) as zz:
          check=pd.read_csv(zz.open('predictions.csv')).merge(g[keys+['k','n']],on=keys,validate='one_to_one')
        assert np.isclose(st3_scores(check)['contrast'],b['contrast'],rtol=0,atol=1e-12)
        r['archive']=arc.name
    (out/'eight_report.json').write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2),flush=True)


if __name__ == "__main__":
    main()
