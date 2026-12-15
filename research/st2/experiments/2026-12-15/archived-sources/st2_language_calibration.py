"""Regularized calibration by target language, fitted on Train predictions only."""
from pathlib import Path
import json
import pandas as pd,numpy as np
from scipy.special import logit,expit
from scipy.linalg import solve
from research.data import KEYS
from research.metrics import st2_scores,vote_log_loss
from research.st2.model import SCENARIO
from st2_latent_profiles import ci
read=pd.read_csv
a=read('st2_regional_attention_oof.csv.gz')
g=read('st2_adaptive_gate_oof.csv.gz')
a=a.drop(columns='anchor').merge(g,on=KEYS['st2']+['mask','fold'],validate='one_to_one').rename(columns={'gate_anchor':'anchor'})
de=read('st2_adaptive_gate_scored.csv').assign(mask=0).rename(columns={'gate-0.002':'anchor'})
assert len(de)==2320 and not set(de.painting)&set(a.painting)
lg=lambda p:logit(np.clip(p,.01,.99))
ml=sorted(a.target_language.unique())
def pack(d,dest,context):
    p=d.anchor.to_numpy(dtype=float)
    z=lg(p)
    src=d[SCENARIO+['source_language','source_p_positive']].drop_duplicates()
    stats=src.groupby(SCENARIO).source_p_positive.agg(['size','mean','std']).fillna(0.)
    d=d.join(stats,on=SCENARIO)
    code=pd.get_dummies(pd.Categorical(d.target_language,categories=ml),dtype=float).to_numpy()
    core=np.column_stack([np.ones(len(d)),z,0.50*(z**2-1),.5*np.abs(z)])
    if context:
        q=(d['mean'].to_numpy()-.68)*3
        h=(d['size'].to_numpy()-5)/2
        u=(d['std'].to_numpy()-.24)*5
        core=np.column_stack([core,q,h,u,q*z,h*z,u*z])
    if dest: core=np.column_stack([core,code,code*z[:,None]])
    y=(d.k/d.n).to_numpy()
    t=d.groupby(['target_language','source_language']).painting.transform('size')
    num=d[['target_language','source_language']].drop_duplicates().groupby('target_language').size()
    w=(1/t/d.target_language.map(num)).to_numpy()
    return y,core,z,w/w.sum()
def fit(data,pen):
    y,X,z,w=data
    n=X.shape[1];weights=np.ones(n)*pen
    weights[0]=pen*.5
    if n>=2*len(ml):
        weights[-2*len(ml):]*=1.4/len(ml)
    b=np.zeros(n)
    for t in range(30):
        p=expit(z+X@b)
        fac=w*p*(1-p)
        dd=solve((X.T*fac)@X+np.diag(weights),X.T@(w*(y-p))-weights*b,assume_a='pos')
        b=b+dd
        if np.max(np.abs(dd))<1e-7:break
    return b
options=[(i,j,r) for i,j in [(False,False),(True,False),(True,True)] for r in (.03,.12,.5)]
def arms(train,hold):
    res={'anchor':hold.anchor}
    for dst,ctx,p in options:
        fst=pack(train,dst,ctx);snd=pack(hold,dst,ctx)
        b=fit(fst,p);delta=np.clip(snd[1]@b,-.35,.35)
        q=expit(snd[2]+delta)
        res[f'cal|{int(dst)}|{int(ctx)}|{p}']=q
    return res
def sc(o,p):return st2_scores(o.assign(p_positive=p))['log_loss']
cv=[]
for f,b in a.groupby('fold'):
    r=arms(a.loc[a.fold.ne(f)],b)
    cv.append({k:sc(b,p) for k,p in r.items()})
    assert abs(cv[-1]['anchor']-[.6086327850985142,.7012410435672096,.6341768652449263][int(f)])<1e-7
av=pd.DataFrame(cv).mean().sort_values()
ks=['anchor']+[min((k for k in av.index if k.startswith(pre)),key=lambda k:av[k]) for pre in ('cal|0','cal|1')]
r=arms(a,de)
assert abs(sc(de,r['anchor'])-.6932202408789294)<1e-10
report={'cv':[ {k:f[k] for k in ks} for f in cv],'cv_mean':{k:float(av[k]) for k in ks},
 'dev':{k:sc(de,r[k]) for k in ks},'dev_ci95':{k:ci(de,r[k],r['anchor']) for k in ks[1:]},
 'cv_limit':'Leave-fold-out second-stage estimate starts from cross-fitted predictions, not fully nested.'}
print(json.dumps(report,indent=2))
Path('st2_language_calibration_result.json').write_text(json.dumps(report,indent=2))
de[KEYS['st2']+['source_p_positive','k','n']].assign(**{k:r[k] for k in ks[1:]}).to_csv('st2_language_calibration_scored.csv',index=False)
