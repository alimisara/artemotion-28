"""Cross-fit conservative residual corrections against exact incumbent using only released inference inputs."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from st2_latent_profiles import tr,dev,allg,folds,subset,ci,score,lg
from research.data import KEYS
from research.st2.model import simulate,SCENARIO,TARGET
K=KEYS['st2']
experiments={
 'material':'st2_weakvotes',
 'posterior':'st2_augmented_posterior',
 'visual':'st2_continuous_posterior'}
recipes={}
for key,ex in experiments.items():
    r=json.loads(Path(ex+'_result.json').read_text())
    recipes[key]=min([k for k in r['cv_mean'] if k!='anchor'],key=lambda k:r['cv_mean'][k])
anchor_dev=pd.read_csv('ST2_Development_DINO_Adapte_0.69265.zip').rename(columns={'p_positive':'anchor'})
anchor_train=pd.read_csv('st2_dino_rank8_anchor_oof.csv.gz').rename(columns={'gate_anchor':'anchor'})
sc=simulate(tr,4,815)
def assemble(s,devsplit=False):
    rows=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    if devsplit:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        rows=rows.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        ix=K
        a=anchor_dev
    else:
        ix=K+['mask']
        a=anchor_train
    out=rows.merge(a,on=ix,validate='one_to_one')
    assert len(out)==len(rows)
    for key,ex in experiments.items():
        filename=ex+('_scored.csv' if devsplit else '_oof.csv.gz')
        x=pd.read_csv(filename,usecols=ix+[recipes[key]])
        out=out.merge(x.rename(columns={recipes[key]:key}),on=ix,validate='one_to_one')
        assert len(out)==len(rows)
    stat=s.sources.groupby(SCENARIO).source_p_positive.agg(['std','count']).fillna(0)
    out=out.join(stat,on=SCENARIO)
    return out
def features(z,context):
    delta=lg(z[list(experiments)].to_numpy())-lg(z.anchor.to_numpy())[:,None]
    if not context:return delta
    # Only quantities known when predicting: baseline confidence, source count and agreement.
    x=np.c_[np.clip((z['count']-5)/3,-1,1),np.clip((z['std']-.29)/.2,-1,1),
            np.clip((np.abs(z.anchor-.5)-.21)/.2,-1,1)]
    return np.column_stack([delta]+[delta*v[:,None] for v in x.T])
def fit(a,b,s,ctx):
    X,Y=features(a,ctx),features(b,ctx)
    base=lg(a.anchor);test=lg(b.anchor)
    target=(a.k/a.n).to_numpy()
    pair=a.groupby(['target_language','source_language']).k.transform('size')
    count=a[['target_language','source_language']].drop_duplicates().groupby('target_language').size()
    w=1/(a.target_language.map(count).to_numpy()*pair.to_numpy());w/=w.sum()
    def fn(co):
        l=base+X@co;err=expit(l)-target
        return np.sum(w*(np.logaddexp(0,l)-target*l))+.5*s*co@co,X.T@(w*err)+s*co
    box=[(0,1)]*len(experiments)+[(-.6,.6)]*(X.shape[1]-len(experiments))
    r=minimize(fn,np.zeros(X.shape[1]),jac=True,bounds=box,method='L-BFGS-B',options={'gtol':1e-9})
    assert r.success
    return expit(test+Y@r.x),r.x.tolist()
a=assemble(sc);cv=[];arms=[(s,c) for s in (.00025,.001,.004) for c in (False,True)]
outs=[]
for fold in sorted(a.fold.unique()):
    z=a.loc[a.fold.eq(fold)].copy()
    pred={k:fit(a.loc[a.fold.ne(fold)],z,*k)[0] for k in arms}
    cv.append({'anchor':score(z,z.anchor),**{str(k):score(z,p) for k,p in pred.items()}})
    outs.append(z[K+['mask','fold','anchor']].assign(**{str(k):p for k,p in pred.items()}))
    print(fold,sorted(cv[-1].items(),key=lambda x:x[1])[:5],flush=True)
avg=pd.DataFrame(cv).mean(); win=min(arms,key=lambda k:avg[str(k)])
o=assemble(dev,True)
p,w=fit(a,o,*win)
assert abs(score(o,o.anchor)-.6926519750332601)<1e-8
assert len(o)==2320 and o.painting.nunique()==83
r={'recipes':recipes,'variant':str(win),'weights':w,'cv':[{k:e[k] for k in ('anchor',str(win))} for e in cv],
   'cv_mean':{k:avg[k] for k in ('anchor',str(win))},'dev':{'anchor':score(o,o.anchor),'stack':score(o,p)},'dev_ci95':ci(o,p,o.anchor)}
o[K+['k','n','source_p_positive']].assign(stack=p).to_csv('st2_stack_report_scored.csv',index=False)
pd.concat(outs)[K+['mask','fold','anchor',str(win)]].rename(columns={str(win):'stack'}).to_csv('st2_stack_report_oof.csv.gz',index=False)
Path('st2_stack_report_result.json').write_text(json.dumps(r,indent=2))
print(json.dumps(r,indent=2))
