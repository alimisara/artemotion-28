"""Train-fold selection of a conditional covariance correction for ArtEmotion-28 ST2."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from research.data import KEYS
from research.metrics import st2_scores, vote_log_loss
from research.st2.model import SCENARIO, TARGET, simulate, from_phase, Scenarios
from research.st2.model import priors, features, logistic_matrix

ROOT=Path('repo')
allg=pd.read_csv(ROOT/'tables/multilingual/dataset_eligible_group_votes.csv')
train=allg.query("split=='train'").copy()
phase=pd.read_csv(ROOT/'phase_inputs/dev/st2_test.csv')
scdev=from_phase(phase)
inc=pd.read_csv('ST2_Development_Images_et_Votes_0.70135.zip').rename(columns={'p_positive':'anchor'})
folds=pd.read_csv(ROOT/'results/original-st2/painting_folds.csv')
lang=sorted(train.language.unique())
painting=sorted(set(train.painting)|set(phase.painting))
assert not set(train.painting)&set(phase.painting)
ix={p:i for i,p in enumerate(painting)}
li={l:i for i,l in enumerate(lang)}
pv=train.pivot(index='painting',columns='language',values='p_positive').reindex(index=painting,columns=lang).to_numpy()
kv=train.pivot(index='painting',columns='language',values='k').reindex(index=painting,columns=lang).to_numpy()
nv=train.pivot(index='painting',columns='language',values='n').reindex(index=painting,columns=lang).to_numpy()
sims=[]
for f in ('openclip_frozen_features.npz','siglip2_frozen_features.npz'):
    bank=np.load(f,allow_pickle=False)
    v=pd.DataFrame(bank['features'],index=bank['paintings']).reindex(painting).to_numpy(dtype='float32')
    ok=np.isfinite(v).all(1)
    filled=np.nan_to_num(v)
    filled=filled/np.maximum(np.linalg.norm(filled,axis=1,keepdims=True),1e-7)
    sims.append((filled@filled.T,ok[:,None]&ok[None,:]))
support=sims[0][1].astype(float)+sims[1][1].astype(float)
sim=(sims[0][0]+sims[1][0])/np.maximum(support,1)
sim[support==0]=-np.inf
np.fill_diagonal(sim,-np.inf)

def simil_mean(row,train_ix,prior):
    s=sim[np.ix_(row,train_ix)]
    pick=np.argpartition(-s,63,axis=1)[:,:64]
    top=np.take_along_axis(s,pick,axis=1)
    w=np.where(np.isfinite(top),np.exp(np.clip((top-.9)/.10,-20,5)),0)
    y=pv[train_ix][pick]
    # Smoothing jointly over neighbors and the marginal prior.
    w=w[:,:,None]*np.isfinite(y)
    return ((w*np.nan_to_num(y)).sum(1)+.8*prior)/ (w.sum(1)+.8)

def build(fit,sc,visual):
    tr=np.array([ix[p] for p in sorted(fit.painting.unique())])
    p0=np.nansum(kv[tr],axis=0)/np.nansum(nv[tr],axis=0)
    q=np.array([ix[p] for p in sorted(sc.targets.painting.unique())])
    mu=simil_mean(q,tr,p0) if visual else np.repeat(p0[None],len(q),0)
    tr_mu=simil_mean(tr,tr,p0) if visual else p0[None]
    diff=pv[tr]-tr_mu
    diff=diff-np.nanmean(diff,axis=0)
    pres=np.isfinite(diff).astype(float)
    vv=np.nan_to_num(diff)
    nn=pres.T@pres
    cov=(vv.T@vv)/np.maximum(nn,1)
    diag=cov.diagonal().copy()
    mask=~np.eye(len(lang),dtype=bool)
    avg=(cov[mask]*nn[mask]).sum()/nn[mask].sum()
    common=np.full_like(cov,max(avg,0))
    np.fill_diagonal(common,diag)
    out=sc.targets[TARGET].copy().reset_index(drop=True)
    obs=sc.sources.groupby(SCENARIO,sort=False)
    lookup={int(k):i for i,k in enumerate(q)}
    pack=[]
    for (p,m),rr in out.groupby(SCENARIO,sort=False):
        z=obs.get_group((p,m))
        oi=np.array([li[l] for l in z.source_language])
        ti=np.array([li[l] for l in rr.target_language])
        assert not np.intersect1d(oi,ti).size
        mean=mu[lookup[ix[p]]]
        pack.append((rr.index.to_numpy(),oi,ti,z.source_p_positive.to_numpy()-mean[oi],mean[ti]))
    def predict(c,noise):
        ev,vec=np.linalg.eigh(c)
        c=(vec*np.maximum(ev,1e-4))@vec.T
        ans=np.empty(len(out))
        for rows,oi,ti,e,p in pack:
            a=c[np.ix_(oi,oi)]+np.eye(len(oi))*noise
            ans[rows]=p+c[np.ix_(ti,oi)]@np.linalg.solve(a,e)
        return np.clip(ans,.01,.99)
    res={}
    for ridge in (.015,.05):
        base=predict(common,ridge)
        res[f'common-{ridge}']=base
        for shrink in (30,125,500):
            s=nn/(nn+shrink)
            c=s*cov+(1-s)*common
            res[f'struct-{ridge}-{shrink}']=predict(c,ridge)
    return out.assign(**res)

def margin(p): return logit(np.clip(p,.01,.99))
def evaluate(o,p): return st2_scores(o.assign(p_positive=p))['log_loss']
def comp(fit, tr_s, pred_s, anchor_preds=None):
    tr_set=set(fit.painting)
    assert not tr_set&set(pred_s.targets.painting)
    pr,pool=priors(fit)
    rows=features(tr_s,pr,pool); test=features(pred_s,pr,pool)
    X=logistic_matrix(rows,pr.index)
    lr=LogisticRegression(C=.03,max_iter=220)
    lr.fit(np.vstack((X,X)),np.repeat([1,0],len(X)),sample_weight=np.r_[rows.k,rows.n-rows.k])
    pred=test[TARGET].copy().assign(proxy=lr.predict_proba(logistic_matrix(test,pr.index))[:,1])
    raw={}
    for mode in ('votes','visual'):
        z=build(fit,pred_s,mode=='visual')
        for name in z.columns[len(TARGET):]:
            raw[f'{mode}-{name}']=z[name].to_numpy()
        assert z[TARGET].reset_index(drop=True).equals(test[TARGET].reset_index(drop=True))
    p=pred.assign(**raw)
    triples=pred_s.triples if len(pred_s.triples) else pred_s.sources.merge(pred_s.targets,on=SCENARIO,validate='many_to_many')
    o=triples.merge(p,on=TARGET,validate='many_to_one')
    if anchor_preds is not None:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor_preds,on=KEYS['st2'],validate='one_to_one')
        assert len(o)==len(triples)==2320 and o.painting.nunique()==83
    return o

def subset(sc,ids):
    return Scenarios(sc.sources.loc[sc.sources.painting.isin(ids)],sc.targets.loc[sc.targets.painting.isin(ids)],sc.triples)
grid=[]
for mode in ('votes','visual'):
 for r in (.015,.05):
  for s in (30,125,500):
   for alpha in (.25,.5,1.):
    grid.append((f'{mode}-struct-{r}-{s}', f'{mode}-common-{r}',alpha))
def arms(o,anchor):
    p=o[anchor].to_numpy()
    ans={'incumbent':p}
    for new,old,w in grid:
        # Compare a pure covariance change and an independently trained direct blend.
        ans[f'offset|{new}|{w}']=expit(margin(p)+w*(margin(o[new])-margin(o[old])))
        if w<1: ans[f'blend|{new}|{w}']=expit((1-w)*margin(p)+w*margin(o[new]))
    return ans

def paired(o,p,q):
    d=vote_log_loss(o.k,o.n,p)-vote_log_loss(o.k,o.n,q)
    pivot=o.assign(delta=d).pivot(index='painting',columns=['target_language','source_language'],values='delta')
    a=pivot.to_numpy(); b=np.random.default_rng(20261212).multinomial(len(a),np.ones(len(a))/len(a),6000)
    n=b@np.isfinite(a); sums=b@np.nan_to_num(a)
    av=np.divide(sums,n,out=np.full_like(sums,np.nan),where=n>0)
    labs=pivot.columns.get_level_values(0)
    return np.quantile(np.nanmean(np.column_stack([np.nanmean(av[:,labs==l],axis=1) for l in labs.unique()]),axis=1),[.025,.975]).tolist()

sc=simulate(train,5,42)
cv=[]
for f,b in folds.groupby('fold'):
    hold=set(b.painting)
    subset_g=train.loc[~train.painting.isin(hold)]
    ids=set(subset_g.painting)
    o=comp(subset_g,subset(sc,ids),subset(sc,hold))
    v={k:evaluate(o,p) for k,p in arms(o,'proxy').items()}
    cv.append(v)
    print('fold',f,'base',v['incumbent'],'best',sorted(v.items(),key=lambda i:i[1])[:3],flush=True)
mean=pd.DataFrame(cv).mean().sort_values()
short=['incumbent']+[min((k for k in mean.index if k.startswith(t)),key=lambda k:mean[k]) for t in ('offset','blend')]
print('selected',[(k,mean[k]) for k in short],flush=True)
o=comp(train,sc,scdev,inc)
assert abs(evaluate(o,o.anchor)-.7013515853712243)<1e-8
dp=arms(o,'anchor')
summary={'cv_mean':{k:float(mean[k]) for k in short},
 'cv_folds':[{k:v[k] for k in short} for v in cv],
 'dev':{k:evaluate(o,dp[k]) for k in short},
 'dev_ci95_vs_0.70135':{k:paired(o,dp[k],dp['incumbent']) for k in short[1:]}}
Path('st2_covariance_result.json').write_text(json.dumps(summary,indent=2))
o[KEYS['st2']+['k','n','source_p_positive','anchor']].assign(**{k:dp[k] for k in short[1:]}).to_csv('st2_covariance_scored.csv',index=False)
print(json.dumps(summary,indent=2),flush=True)
