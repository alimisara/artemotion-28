"""ST3 language-coupled ridge; Train-only selection against the prior low-count incumbent."""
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
    X=F['multi']; L=len(la)
    variants={'couple32':(.32,.5,False),'couple65':(.65,.5,False),
              'couple65_largerC':(.65,.8,False),'saturate':(0,.5,True),'couple32_sat':(.32,.5,True)}
    P={n:np.zeros_like(K) for n in ['sig','previous',*variants]}
    for f in range(4):
        t=valid&(fold!=f); v=valid&(fold==f)
        assert not np.any(t&v)
        basec,theta=fit2(X[t],X[t|v],K[t],N[t])
        subs=t[t|v]
        cor=covariance(K[t],N[t],basec[subs])
        P['previous'][v]=basec[~subs]
        P['sig'][v]=fit(F['sig'][t],F['sig'][v],K[t],N[t],.3, 1., 1., 0., 0.)
        for key,(strength,c,ss) in variants.items():
            p=np.linalg.inv((1-strength)*np.eye(L)+strength*cor) if strength else None
            P[key][v]=fit2(X[t],X[v],K[t],N[t],prec=p,C=c,start=theta,saturate=ss)[0]
        print('fold',f, {k:float(contrast(x[v],pt[v],N[v]>=5).mean()) for k,x in P.items()},flush=True)
    prior=.25*P['sig']+.75*P['previous']
    selection=[]
    for name in variants:
        for weight in (.25,.5,.75,1.):
            q=prior+.75*weight*(P[name]-P['previous'])
            s=float(contrast(np.clip(q[valid],1e-6,1-1e-6),pt[valid],N[valid]>=5).mean())
            selection.append((s,name,weight))
    selection.sort(reverse=True)
    s,name,weight=selection[0]
    base_cv=float(contrast(prior[valid],pt[valid],N[valid]>=5).mean())
    Q=prior+.75*weight*(P[name]-P['previous'])
    fd=[float(contrast(Q[v],pt[v],N[v]>=5).mean()-contrast(prior[v],pt[v],N[v]>=5).mean())
        for v in [valid&(fold==f) for f in range(4)]]
    # This pre-declared Train criterion avoids querying Dev if the model does not improve CV.
    if s<=base_cv:
        r=dict(selection=name,weight=weight,baseline_oof=base_cv,new_oof=s,fold_deltas=fd,status='not selected on Train',train_top=selection[:8])
    else:
        baseq,theta=fit2(X[valid],X,K[valid],N[valid])
        cor=covariance(K[valid],N[valid],baseq[valid])
        strength,c,ss=variants[name]
        pp=np.linalg.inv((1-strength)*np.eye(L)+strength*cor) if strength else None
        newq=fit2(X[valid],X,K[valid],N[valid],prec=pp,C=c,start=theta,saturate=ss)[0]
        q=np.where(devv[pde],np.clip(anchor+.75*weight*(newq[pde,lde]-baseq[pde,lde]),1e-6,1-1e-6),anchor)
        a=st3_scores(g.assign(p_positive=anchor)); b=st3_scores(g.assign(p_positive=q))
        d=(b['by_painting']-a['by_painting']).to_numpy()
        ci=np.quantile(np.random.default_rng(5735).choice(d,(30000,len(d)),replace=True).mean(1),[.025,.975])
        r=dict(selection=name,weight=weight,baseline_oof=base_cv,new_oof=s,fold_deltas=fd,dev_rows=len(g),dev_paintings=g.painting.nunique(),
               eligible=len(d),baseline_contrast=float(a['contrast']),candidate_contrast=float(b['contrast']),
               baseline_loss=float(a['log_loss']),candidate_loss=float(b['log_loss']),bootstrap95=ci.tolist(),train_top=selection[:8])
        if b['contrast']>a['contrast']:
            arc=out/'ST3_Development_Couplage_Langues.zip'
            write_submission(arc,'st3',dv,{'predictions.csv':g[keys].assign(p_positive=q)})
            validate_zip(arc,'st3',dv)
            with ZipFile(arc) as z:
                check=pd.read_csv(z.open('predictions.csv')).merge(g[keys+['k','n']],on=keys,validate='one_to_one')
            assert np.isclose(st3_scores(check)['contrast'],b['contrast'],rtol=0,atol=1e-12)
            r['archive']=arc.name
    (out/'coupling_report.json').write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2),flush=True)


if __name__ == "__main__":
    main()
