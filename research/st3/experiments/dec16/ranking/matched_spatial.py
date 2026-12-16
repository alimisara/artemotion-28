"""Add a matched, Train-selected spatial residual to the calibrated ST3 incumbent."""
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
from research.metrics import st3_scores
from research.submission import write_submission, validate_zip
from research.st3.experiments.dec16.common import load_experiment, contrast, fit2
from .calibration import forecasts,train_cal,split
from .latent_calibration import correct_incumbent,INCUMBENT_ALPHA,INCUMBENT_RIDGE
from .spatial import spatial_features,spatial_inputs,base_setup

def run():
    e=load_experiment()
    r=spatial_inputs(e)
    old=np.zeros_like(e.K)
    effects=np.zeros_like(e.K)
    for f in range(4):
        T=e.valid&(e.fold!=f); V=e.valid&(e.fold==f)
        t1,t2=split(T,4210+f)
        raw=np.zeros_like(e.K)
        raw[t1]=forecasts(e,t2)[t1]
        raw[t2]=forecasts(e,t1)[t2]
        ci=train_cal(raw[T],e.K[T],e.N[T],INCUMBENT_ALPHA,INCUMBENT_RIDGE)
        X,q,_,prec,sig=base_setup(e,T)
        old[V]=correct_incumbent((.25*sig[V]+.75*q[V]).clip(.001,.999),ci)
        F=np.column_stack([X,spatial_features(r,T,'spatial',.32)])
        q2,_=fit2(F[T],F[V],e.K[T],e.N[T],prec=prec)
        effects[V]=.75*(q2-q[V])
        print(f,'matched reference',float(contrast(old[V],e.pt[V],e.N[V]>=5).mean()),flush=True)
    ref=float(contrast(old[e.valid],e.pt[e.valid],e.N[e.valid]>=5).mean())
    scores=[]
    for w in (.1,.2,.4,.65,1):
      z=(old+w*effects).clip(.001,.999)
      scores.append((float(contrast(z[e.valid],e.pt[e.valid],e.N[e.valid]>=5).mean()),w))
    best,w=max(scores)
    z=(old+w*effects).clip(.001,.999)
    fs=[float(contrast(z[v],e.pt[v],e.N[v]>=5).mean()-contrast(old[v],e.pt[v],e.N[v]>=5).mean()) for v in [e.valid&(e.fold==f) for f in range(4)]]
    res=dict(blend=w,train_ref=ref,train_new=best,fold_deltas=fs,train_scores=sorted(scores,reverse=True))
    if best<=ref:
        res['status']='no Train improvement; Development not opened'
    else:
        T=e.valid
        X,q,_,prec,_=base_setup(e,T)
        F=np.column_stack([X,spatial_features(r,T,'spatial',.32)])
        q2,_=fit2(F[T],F,e.K[T],e.N[T],prec=prec)
        delta=.75*(q2-q)[e.pde,e.lde]
        p=np.where(e.devv[e.pde],np.clip(e.anchor+w*delta,1e-6,1-1e-6),e.anchor)
        a=st3_scores(e.g.assign(p_positive=e.anchor)); b=st3_scores(e.g.assign(p_positive=p))
        d=(b['by_painting']-a['by_painting']).to_numpy()
        ci=np.quantile(np.random.default_rng(5145).choice(d,(30000,len(d)),replace=True).mean(1),[.025,.975])
        res.update(dev_rows=len(e.g),eligible=len(d),baseline=float(a['contrast']),candidate=float(b['contrast']),
                   baseline_loss=float(a['log_loss']),candidate_loss=float(b['log_loss']),ci95=ci.tolist())
        if b['contrast']>a['contrast']:
            f=e.out/'ST3_Development_Calibration_Spatiale.zip'
            write_submission(f,'st3',e.dv,{'predictions.csv':e.g[e.keys].assign(p_positive=p)})
            validate_zip(f,'st3',e.dv)
            with ZipFile(f) as ar:
                chk=pd.read_csv(ar.open('predictions.csv')).merge(e.g[e.keys+['k','n']],on=e.keys,validate='one_to_one')
            assert np.isclose(st3_scores(chk)['contrast'],b['contrast'],rtol=0,atol=1e-12)
            res['archive']=f.name
    (e.out/'matched_metrics.json').write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res,indent=2),flush=True)
if __name__=='__main__':
    run()
