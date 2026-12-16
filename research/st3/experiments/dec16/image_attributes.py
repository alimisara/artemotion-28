"""Explicit language-specific visual attributes for ST3; no text/title metadata."""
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
    images={}
    for key,fp in [('clip_concept','clip_semantic_st2_features.npz'),('palette','st2_palette_features.npz')]:
        z=np.load(fp,allow_pickle=False)
        ix=pd.Index(z['paintings']).get_indexer(pa)
        assert (ix[valid]>=0).all() and (ix[devv]>=0).all()
        images[key]=z['features'][np.maximum(ix,0)].astype(float)

    def featurize(T,mode,scale):
        # All centering/scaling estimated on this fold, before applying to held-out paintings.
        u=[]
        for key in mode:
            B=images[key]
            B=np.clip((B-B[T].mean(0))/np.maximum(B[T].std(0),1e-6),-4,4)
            if key=='clip_concept':
                B=np.column_stack([B,.45*(np.maximum(B,0)**2)])
            u.append(B*(scale/(len(mode)*B.shape[1])**.5))
        return np.column_stack([F['multi'],*u])

    ar={'concept_small':(('clip_concept',),.22),'concept_medium':(('clip_concept',),.45),
        'palette_small':(('palette',),.22),'concept_palette':(('clip_concept','palette'),.40)}
    P={n:np.zeros_like(K) for n in ['sig','previous',*ar]}
    for f in range(4):
        t=valid&(fold!=f);v=valid&(fold==f)
        X=F['multi']; P['previous'][v]=fit2(X[t],X[v],K[t],N[t])[0]
        P['sig'][v]=fit(F['sig'][t],F['sig'][v],K[t],N[t],.3, 1., 1., 0., 0.)
        for key,(mode,scale) in ar.items():
            X=featurize(t,mode,scale)
            P[key][v]=fit2(X[t],X[v],K[t],N[t])[0]
        print('fold',f,{k:float(contrast(x[v],pt[v],N[v]>=5).mean()) for k,x in P.items()},flush=True)
    prior=.25*P['sig']+.75*P['previous']; checks=[]
    for key in ar:
        for w in (.25,.5,.75,1.):
            z=prior+.75*w*(P[key]-P['previous'])
            checks.append((float(contrast(np.clip(z[valid],1e-6,1-1e-6),pt[valid],N[valid]>=5).mean()),key,w))
    checks.sort(reverse=True)
    new_cv,key,w=checks[0]; old_cv=float(contrast(prior[valid],pt[valid],N[valid]>=5).mean())
    Q=prior+.75*w*(P[key]-P['previous'])
    fd=[float(contrast(Q[v],pt[v],N[v]>=5).mean()-contrast(prior[v],pt[v],N[v]>=5).mean())
        for v in [valid&(fold==f) for f in range(4)]]
    r=dict(selection=key,weight=w,baseline_oof=old_cv,new_oof=new_cv,fold_deltas=fd,train_top=checks[:8])
    if new_cv<=old_cv:
        r['status']='not selected on Train'
    else:
        B=F['multi'];X=featurize(valid,*ar[key])
        base=fit2(B[valid],B,K[valid],N[valid])[0]; pred=fit2(X[valid],X,K[valid],N[valid])[0]
        q=np.where(devv[pde],np.clip(anchor+.75*w*(pred[pde,lde]-base[pde,lde]),1e-6,1-1e-6),anchor)
        a=st3_scores(g.assign(p_positive=anchor)); b=st3_scores(g.assign(p_positive=q))
        d=(b['by_painting']-a['by_painting']).to_numpy()
        ci=np.quantile(np.random.default_rng(575).choice(d,(30000,len(d)),replace=True).mean(1),[.025,.975])
        r.update(dev_rows=len(g),dev_paintings=g.painting.nunique(),eligible=len(d),
               baseline_contrast=float(a['contrast']),candidate_contrast=float(b['contrast']),
               baseline_loss=float(a['log_loss']),candidate_loss=float(b['log_loss']),bootstrap95=ci.tolist())
        if b['contrast']>a['contrast']:
            arc=out/'ST3_Development_Attributs_Visuels.zip'
            write_submission(arc,'st3',dv,{'predictions.csv':g[keys].assign(p_positive=q)})
            validate_zip(arc,'st3',dv)
            with ZipFile(arc) as z:
                check=pd.read_csv(z.open('predictions.csv')).merge(g[keys+['k','n']],on=keys,validate='one_to_one')
            assert np.isclose(st3_scores(check)['contrast'],b['contrast'],rtol=0,atol=1e-12)
            r['archive']=arc.name
    (out/'attributes_report.json').write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2),flush=True)


if __name__ == "__main__":
    main()
