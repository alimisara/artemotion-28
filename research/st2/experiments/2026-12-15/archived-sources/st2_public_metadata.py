"""Assess a new DINOv2 visual signal using train-only kernel heads and exact Development anchor."""
import numpy as np,pandas as pd
from pathlib import Path
import json
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.special import logit,expit
from sklearn.linear_model import LogisticRegression
from research.data import KEYS
from research.metrics import st2_scores,vote_log_loss
from research.st2.model import SCENARIO,TARGET,Scenarios,simulate,from_phase,priors,features,logistic_matrix
p=Path('repo')
allg=pd.read_csv(p/'tables/multilingual/dataset_eligible_group_votes.csv')
train=allg.query("split=='train'").copy()
phase=pd.read_csv(p/'phase_inputs/dev/st2_test.csv')
inc=pd.read_csv('ST2_Development_Images_et_Votes_0.70135.zip').rename(columns={'p_positive':'anchor'})
folds=pd.read_csv(p/'results/original-st2/painting_folds.csv')
lang=sorted(train.language.unique())
names=sorted(set(train.painting)|set(phase.painting))
ix={v:i for i,v in enumerate(names)}
jj={v:i for i,v in enumerate(lang)}
assert not set(train.painting)&set(phase.painting)
def kernel(file,series='features'):
    bank=np.load(file,allow_pickle=False)
    v=pd.DataFrame(bank[series],index=bank['paintings']).reindex(names).to_numpy(dtype='float32')
    ok=np.isfinite(v).all(1);v=np.nan_to_num(v)
    v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
    s=v@v.T
    return np.exp(4*(s-1))*(ok[:,None]&ok[None,:])
old=(kernel('siglip2_frozen_features.npz')+kernel('openclip_frozen_features.npz'))*.5
# Only public file identity and public image-directory style.
import re
style_by_id={}
for f in Path('repo/images').glob('*/*'):
    if f.is_file():
        name=f.stem
        if name not in ix: continue
        assert style_by_id.get(name,f.parent.name)==f.parent.name
        style_by_id[name]=f.parent.name
assert len(style_by_id)==len(names)
artist=np.array([n.partition('_')[0] if '_' in n else '@'+n for n in names])
style=np.array([style_by_id[n] for n in names])
matches=[re.search(r'(?:^|-)([1][0-9]{3}|20[0-2][0-9])(?:\(\d+\))?$', n) for n in names]
year=np.array([int(m[1]) if m else np.nan for m in matches])
yr=np.exp(-np.square((year[:,None]-year[None,:])/55)/2)
yr=np.nan_to_num(yr)
artistk=(artist[:,None]==artist[None,:]).astype('float32')
stylek=(style[:,None]==style[None,:]).astype('float32')
meta=.60*artistk+.25*stylek+.15*yr
both=.75*old+.25*meta
dino=meta
def kernel_probs(k,fit,pred,reg):
    ids=np.array([ix[x] for x in sorted(fit.painting.unique())])
    hold=np.array([ix[x] for x in sorted(pred.painting.unique())])
    assert not np.intersect1d(ids,hold).size
    tr=np.zeros((len(names),len(lang)))
    te=tr.copy()
    for l,s in fit.groupby('language'):
        n=s.n.to_numpy(dtype=float)
        y=s.k.to_numpy(dtype=float)/n
        mi=(n*y).sum()/n.sum()
        i=np.array([ix[x] for x in s.painting])
        j=jj[l]
        a=k[np.ix_(i,i)].astype('float64')
        a.flat[::len(a)+1]+=reg*np.median(n)/n
        f=cho_factor(a,lower=True)
        alpha=cho_solve(f,y-mi)
        tr[ids,j]=mi+k[np.ix_(ids,i)]@alpha
        te[hold,j]=mi+k[np.ix_(hold,i)]@alpha
        r=solve_triangular(f[0],np.eye(len(a)),lower=True,check_finite=False)
        # Exact LOO for the annotation target; estimate the weighted mean
        # on that same reduced set rather than including its label.
        diag=(r*r).sum(axis=0)
        mean_without=(n.sum()*mi-n*y)/(n.sum()-n)
        alpha_1=cho_solve(f,np.ones(len(a)))
        tr[i,j]=y-alpha/diag+(mean_without-mi)*alpha_1/diag
    return tr,te

def im_features(sc, r, probs, pri):
    s=sc.sources.copy()
    s['im']=probs[s.painting.map(ix),s.source_language.map(jj)]
    s['prior']=s.source_language.map(pri)
    assert s['prior'].notna().all()
    s['dev_img']=s.source_p_positive-s.im
    s['dev_avg']=s.source_p_positive-s.prior
    s['im_uplift']=s.im-s.prior
    mate=s.groupby(SCENARIO)[['dev_img','dev_avg','im_uplift']].mean()
    t=r.join(mate,on=SCENARIO)
    q=probs[r.painting.map(ix),r.target_language.map(jj)]
    u=q-r.target_language.map(pri).to_numpy()
    cat=pd.get_dummies(pd.Categorical(r.target_language,categories=lang),dtype=float).to_numpy()
    # Target visual departure, visual consensus, and degree of confirmation by observers.
    z=np.column_stack([u,t.im_uplift,t.dev_img,t.dev_img*u,u[:,None]*cat*.5])
    return z

def lr_fit(x,r):
    m=LogisticRegression(C=.05,max_iter=200)
    m.fit(np.vstack([x,x]),np.repeat([1,0],len(x)),sample_weight=np.r_[r.k,r.n-r.k])
    return m

def matrix(x):
    a=logistic_matrix(x,lang)
    return np.nan_to_num(a)

def comp(fit,sc0,sc1,dev=False):
    pr,pool=priors(fit)
    assert sorted(pr.index)==lang
    t,q=features(sc0,pr,pool),features(sc1,pr,pool)
    xt,xq=matrix(t),matrix(q)
    preds={'proxy':lr_fit(xt,t).predict_proba(xq)[:,1]}
    for reg in (2.,12.):
        for label,k in [('old',old),('new',both),('meta',dino)]:
            a,b=kernel_probs(k,fit,q,reg)
            u,v=im_features(sc0,t,a,pr),im_features(sc1,q,b,pr)
            w,z=np.column_stack([xt,u]),np.column_stack([xq,v])
            preds[f'{label}-{reg}']=lr_fit(w,t).predict_proba(z)[:,1]
    pred=q[TARGET].assign(**preds)
    triples=sc1.triples if len(sc1.triples) else sc1.sources.merge(sc1.targets,on=SCENARIO,validate='many_to_many')
    o=triples.merge(pred,on=TARGET,validate='many_to_one')
    if dev:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(inc,on=KEYS['st2'],validate='one_to_one')
        assert len(o)==len(triples)==2320
    return o

def lg(p):return logit(np.clip(p,.01,.99))
def score(o,p,e=False):return st2_scores(o.assign(p_positive=p),evaluation=e)['log_loss']
def arms(o,key):
    a=o[key].to_numpy()
    res={'anchor':a}
    for r in (2.,12.):
        for m in ('new','meta'):
            for w in (.25,.5,1.):
                oldv=lg(o[f'old-{r}'])
                v=lg(o[f'{m}-{r}'])
                res[f'offset:{m}:{r}:{w}']=expit(lg(a)+w*(v-oldv))
                if w<1: res[f'blend:{m}:{r}:{w}']=expit((1-w)*lg(a)+w*v)
    return res
def subset(sc,ids):
    return Scenarios(sc.sources.loc[sc.sources.painting.isin(ids)],sc.targets.loc[sc.targets.painting.isin(ids)],sc.triples)
def ci(o,p,q):
    d=vote_log_loss(o.k,o.n,p)-vote_log_loss(o.k,o.n,q)
    pivot=o.assign(delta=d).pivot(index='painting',columns=['target_language','source_language'],values='delta')
    a=pivot.to_numpy(); b=np.random.default_rng(20261212).multinomial(len(a),np.ones(len(a))/len(a),6000)
    n=b@np.isfinite(a); sums=b@np.nan_to_num(a)
    av=np.divide(sums,n,out=np.full_like(sums,np.nan),where=n>0)
    labs=pivot.columns.get_level_values(0)
    return np.quantile(np.nanmean(np.column_stack([np.nanmean(av[:,labs==l],axis=1) for l in labs.unique()]),axis=1),[.025,.975]).tolist()
cv=[]
sc=simulate(train,4,42)
for f,r in folds.groupby('fold'):
    ids=set(r.painting)
    fit=train.loc[~train.painting.isin(ids)]
    o=comp(fit,subset(sc,set(fit.painting)),subset(sc,ids))
    ar=arms(o,'proxy')
    cv.append({a:score(o,v) for a,v in ar.items()})
    print('fold',f,'proxy',cv[-1]['anchor'],'leaders',sorted(cv[-1].items(),key=lambda z:z[1])[:4],flush=True)
means=pd.DataFrame(cv).mean().sort_values()
keys=['anchor']+[min((k for k in means.index if k.startswith(t)),key=lambda k:means[k]) for t in ('offset','blend')]
print('selected',[(k,means[k]) for k in keys],flush=True)
o=comp(train,sc,from_phase(phase),True)
arm=arms(o,'anchor')
assert abs(score(o,arm['anchor'])-.7013515853712243)<1e-8
report={'cv':[{k:r[k] for k in keys} for r in cv],
        'cv_mean':{k:float(means[k]) for k in keys},
        'dev':{k:score(o,arm[k]) for k in keys},
        'dev_eval_support':{k:score(o,arm[k],True) for k in keys},
        'dev_ci95':{k:ci(o,arm[k],arm['anchor']) for k in keys[1:]},
        'standalones_dev':{k:score(o,o[k]) for k in o if k.startswith(('old-','new-','meta-'))}}
print(json.dumps(report,indent=2),flush=True)
Path('st2_public_metadata_result.json').write_text(json.dumps(report,indent=2))
o[KEYS['st2']+['k','n','source_p_positive']].assign(**{k:arm[k] for k in keys}).to_csv('st2_public_metadata_scored.csv',index=False)
