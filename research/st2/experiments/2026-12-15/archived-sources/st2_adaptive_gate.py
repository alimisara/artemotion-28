"""Train a small, regularized blend gate on painting-fold predictions; never fit on Development."""
from pathlib import Path
import json
import re
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from research.metrics import st2_scores,vote_log_loss
from research.data import KEYS
from research.st2.model import SCENARIO

r=json.loads(Path('st2_regional_attention_result.json').read_text())
base=r['anchor_zip']
best=[k for k in r['cv_mean'] if k.startswith('blend|')][0]
_,epoch,w=best.split('|'); w=float(w)
oof=pd.read_csv('st2_regional_attention_oof.csv.gz')
ev=pd.read_csv('st2_regional_attention_scored.csv').assign(mask=0)
anchor=pd.read_csv(base).rename(columns={'p_positive':'anchor'})
ev=ev.merge(anchor,on=KEYS['st2'],validate='one_to_one')
lg=lambda p:logit(np.clip(p,.01,.99))
oof['second']=lg(oof[f'local-{epoch}'])
ev['second']=(logit(ev[best])-(1-w)*lg(ev.anchor))/w
assert len(ev)==2320 and ev.painting.nunique()==83 and not set(oof.painting)&set(ev.painting)
def reduce(d):
    d=d.copy()
    visible=d[SCENARIO+['source_language','source_p_positive']].drop_duplicates()
    st=visible.groupby(SCENARIO).source_p_positive.agg(['size','mean','std']).fillna(0)
    d=d.join(st,on=SCENARIO)
    t=d.groupby(['target_language','source_language']).painting.transform('size')
    num=d[['target_language','source_language']].drop_duplicates().groupby('target_language').size()
    weights=1/t/d.target_language.map(num)
    weights=weights.to_numpy()/weights.sum()
    a=lg(d.anchor)
    delta=d.second.to_numpy()-a
    x=np.column_stack((np.ones(len(d)),(d['size']-5)/2,(d['mean']-.65)*3.3,(d['std']-.25)*5,np.abs(delta)))
    return (d.k/d.n).to_numpy(),x,a,delta,weights

def predict(w,d):
    return expit(d[2]+expit(d[1]@w)*d[3])
def fit(d,penalty):
    y,x,a,delta,wt=d
    init=np.array([logit(w),0.,0.,0.,0.])
    def obj(b):
        bw=expit(x@b);l=a+bw*delta;p=expit(l); diff=b-init
        loss=np.dot(wt,np.logaddexp(0,l)-y*l)+penalty*np.dot(diff,diff)
        grad=(wt*(p-y)*bw*(1-bw)*delta)@x+2*penalty*diff
        return loss,grad
    b=minimize(obj,init,jac=True,method='L-BFGS-B',bounds=[(-4,2)]+[(-2,2)]*4)
    assert b.success,b.message
    return b.x
def sc(d,p):return st2_scores(d.assign(p_positive=p))['log_loss']
def arms_for(train,test,ps):
    rr=reduce(test);a=lg(test.anchor);b=test.second.to_numpy()
    return {'anchor':test.anchor.to_numpy(),'fixed':expit((1-w)*a+w*b),**{f'gate-{p}':predict(fit(reduce(train),p),rr) for p in ps}}
ps=(.002,.015,.08)
cv=[]
fold_arms=[]
for f,h in oof.groupby('fold'):
    ftr=oof.loc[oof.fold.ne(f)]
    ar=arms_for(ftr,h,ps)
    cv.append({k:sc(h,v) for k,v in ar.items()})
    fold_arms.append(h[['painting','mask','source_language','target_language','fold']].assign(**{k:ar[k] for k in ar if k.startswith('gate-')}))
cv_avg=pd.DataFrame(cv).mean()
picked=min([k for k in cv_avg.index if k.startswith('gate')],key=lambda k:cv_avg[k])
keys=['anchor','fixed',picked]
pd.concat(fold_arms)[KEYS['st2']+['mask','fold',picked]].rename(columns={picked:'gate_anchor'}).to_csv('st2_adaptive_gate_oof.csv.gz',index=False)
ar=arms_for(oof,ev,ps)
def ci(o,p,q):
    d=vote_log_loss(o.k,o.n,p)-vote_log_loss(o.k,o.n,q)
    pivot=o.assign(delta=d).pivot(index='painting',columns=['target_language','source_language'],values='delta')
    a=pivot.to_numpy(); b=np.random.default_rng(20261212).multinomial(len(a),np.ones(len(a))/len(a),6000)
    n=b@np.isfinite(a); sums=b@np.nan_to_num(a)
    av=np.divide(sums,n,out=np.full_like(sums,np.nan),where=n>0)
    labs=pivot.columns.get_level_values(0)
    return np.quantile(np.nanmean(np.column_stack([np.nanmean(av[:,labs==l],axis=1) for l in labs.unique()]),axis=1),[.025,.975]).tolist()
result={'anchor_zip':base,'regional_base_variant':best,'cv_mean':{k:float(cv_avg[k]) for k in keys},
    'cv':[{k:f[k] for k in keys} for f in cv], 'dev':{k:sc(ev,ar[k]) for k in keys}, 'dev_ci95':{k:ci(ev,ar[k],ar['anchor']) for k in keys[1:]},
    'cv_limit':'Stacking uses cross-fitted first-stage predictions; leave-fold-out gate is not fully nested.'}
print(json.dumps(result,indent=2))
Path('st2_adaptive_gate_result.json').write_text(json.dumps(result,indent=2))
ev[KEYS['st2']+['source_p_positive','k','n']].assign(**{k:ar[k] for k in keys[1:]}).to_csv('st2_adaptive_gate_scored.csv',index=False)
