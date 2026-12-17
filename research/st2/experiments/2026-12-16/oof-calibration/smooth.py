"""Average smooth local calibration functions, checked by held-out fold."""
from adaptive import prepare,design,votes,load_phase,validate_zip,write_submission,K,T,st2_scores
from refine import adjust
import numpy as np,pandas as pd,json,sys
from scipy.special import expit,logit
from pathlib import Path
out=Path('smooth_run')
out.mkdir(exist_ok=True)
path=out/'ST2_Smooth.zip'
def reference(x):
    z=x.scale.to_numpy()
    return adjust(z,.5,1,.5)+.2*np.tanh(x.surprise.to_numpy())*x.prior.to_numpy()
def matrix(x):
    z=x.scale.to_numpy()
    return np.stack([z*np.exp(-(abs(z)/width)**power) for width in [.45,.75,1.05,1.35,1.65] for power in [1,2,4]],axis=1)
def cv():
    d=prepare()
    w=d.groupby(T).w.transform('sum')
    d=d.assign(weight=w).drop_duplicates(T).reset_index(drop=True)
    x=d.filter(regex='^f_').rename(columns=lambda k:k[2:])
    z=reference(x)
    X=matrix(x)
    y=(d.k/d.n).values
    f=d.fold.values
    weight=d.weight.values
    def score(p):
        p=expit(p).clip(.01,.99)
        return np.bincount(f,weights=-weight*(y*np.log2(p)+(1-y)*np.log2(1-p)))
    base=score(z)
    assert abs(base.mean()-.6456085250591584)<1e-10
    # Shrink each smooth correction towards identity using its binomial curvature.
    def estimate(use):
        p=expit(z)
        a=X.T@(weight*use*(y-p))
        b=(X**2).T@(weight*use*p*(1-p))
        return np.clip(a/(b+.001),-.5,.5)/X.shape[1]
    checks=[]
    for i in range(3):
        delta=score(z+X@estimate(f!=i))-base
        checks.append(float(delta[i]))
    coef=estimate(np.ones_like(f))
    delta=score(z+X@coef)-base
    spec=dict(heldout=checks,full_delta=delta.tolist(),coef=coef.tolist(),passed=bool(max(checks)<0 and delta.max()<0))
    print(spec)
    (out/'locked.json').write_text(json.dumps(spec,indent=2))
if __name__=='__main__' and sys.argv[1]=='cv':cv()
