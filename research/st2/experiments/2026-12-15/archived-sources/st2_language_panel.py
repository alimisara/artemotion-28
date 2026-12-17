"""Compare visible official panel metadata versus votes alone (no hidden vote values)."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from research.st2.model import simulate,priors,features,logistic_matrix,TARGET,SCENARIO
from research.data import KEYS
from st2_latent_profiles import tr,dev,gate,anchor,allg,folds,ci,score,lg,subset
from sklearn.decomposition import PCA
items=sorted(set(tr.painting)|set(dev.targets.painting))
z=np.load('dinov2_st2_features.npz',allow_pickle=False)
imgs=pd.DataFrame(z['features'],index=z['paintings']).reindex(items)
assert imgs.notna().all().all()
def design(sc,r,idx,view,mode):
    x=logistic_matrix(r,idx)
    if mode=='votes':return x
    v=view.loc[r.painting].to_numpy()
    if mode=='visual':return np.column_stack([x,.3*v])
    obs=sc.sources[SCENARIO+['source_language']].rename(columns={'source_language':'language'})
    target=sc.targets[SCENARIO+['target_language']].rename(columns={'target_language':'language'})
    eligible=pd.concat([obs,target]).assign(present=1).pivot(index=SCENARIO,columns='language',values='present')
    eligible=eligible.reindex(columns=idx).fillna(0.).loc[pd.MultiIndex.from_frame(r[SCENARIO])].to_numpy()
    target=pd.get_dummies(pd.Categorical(r.target_language,categories=idx),dtype=float).to_numpy()
    # These features are official input IDs and masks, not opinions or labels.
    avail=eligible.sum(1,keepdims=True)
    result=[x,.3*v,.22*eligible,avail/12.,
        .13*(eligible[:,:,None]*target[:,None,:]).reshape(len(r),-1)]
    if mode=='interact':
        result += [.16*(v[:,:,None]*eligible[:,None,:]).reshape(len(r),-1)]
    return np.column_stack(result)
def compare(trsc,tsc,fit,isdev=False,f=None):
    pp,pool=priors(fit)
    model=PCA(n_components=20,whiten=True,svd_solver='randomized',random_state=42)
    model.fit(imgs.loc[sorted(fit.painting.unique())])
    v=pd.DataFrame(np.clip(model.transform(imgs),-5,5),index=imgs.index)
    a,b=[features(s,pp,pool) for s in (trsc,tsc)]
    p=b[TARGET].copy()
    for reg in (.018,.07):
        for mode in ('visual','panel','interact'):
            xx,xy=[design(s,r,pp.index,v,mode) for r,s in ((a,trsc),(b,tsc))]
            l=LogisticRegression(C=reg,max_iter=250)
            l.fit(np.vstack([xx,xx]),np.repeat([1,0],len(a)),sample_weight=np.r_[a.k,a.n-a.k])
            p[f'{mode}-{reg}']=l.predict_proba(xy)[:,1]
    t=tsc.triples if len(tsc.triples) else tsc.sources.merge(tsc.targets,on=SCENARIO,validate='many_to_many')
    o=t.merge(p,on=TARGET,validate='many_to_one')
    if isdev:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor,on=KEYS['st2'],validate='one_to_one')
        assert len(o)==2320 and o.painting.nunique()==83
    else:
        o=o.merge(gate.loc[gate.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'}),
              on=KEYS['st2']+['mask'],validate='one_to_one')
    assert len(o)==len(t)
    return o
def arms(o):
    a=lg(o.anchor); ans={'anchor':o.anchor}
    for r in (.018,.07):
      for q in ('panel','interact'):
        z=lg(o[f'{q}-{r}']); u=lg(o[f'visual-{r}'])
        for w in (.2,.4):
            ans[f'blend|{q}|{r}|{w}']=expit((1-w)*a+w*z)
            ans[f'offset|{q}|{r}|{w}']=expit(a+w*(z-u))
    return ans
cv=[]; ss=simulate(tr,4,815)
for f,b in folds.groupby('fold'):
    h=set(b.painting);fit=tr.loc[~tr.painting.isin(h)]
    o=compare(subset(ss,set(fit.painting)),subset(ss,h),fit,f=f)
    cv.append({k:score(o,p) for k,p in arms(o).items()})
    assert abs(cv[-1]['anchor']-[.6086327850985142,.7012410435672096,.6341768652449263][int(f)])<1e-7
    print(f,sorted(cv[-1].items(),key=lambda x:x[1])[:4],flush=True)
av=pd.DataFrame(cv).mean().sort_values()
ks=['anchor']+[min((k for k in av.index if k.startswith(p)),key=lambda k:av[k]) for p in ('blend','offset')]
o=compare(ss,dev,tr,True);pp=arms(o)
assert abs(score(o,o.anchor)-.6932202408789294)<1e-8
r={'cv':[{k:f[k] for k in ks} for f in cv],'cv_mean':{k:float(av[k]) for k in ks},
  'dev':{k:score(o,pp[k]) for k in ks},'dev_ci95':{k:ci(o,pp[k],pp['anchor']) for k in ks[1:]}}
print(json.dumps(r,indent=2),flush=True)
Path('st2_language_panel_result.json').write_text(json.dumps(r,indent=2))
o[KEYS['st2']+['source_p_positive','k','n']].assign(**{k:pp[k] for k in ks[1:]}).to_csv('st2_language_panel_scored.csv',index=False)
