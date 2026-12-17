"""Train-only nearest paintings and language residual shrinkage for ST3."""
import json
import os
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from research.data import load_annotations, load_phase, painting_folds, sentiment_groups
from research.metrics import st3_scores
from research.submission import write_submission, validate_zip
from research.st3.experiments.layout import experiment_paths

root, out, repo, anchor_path = experiment_paths(__doc__)
keys=['painting','language']
s=sentiment_groups(load_annotations(repo)); tr=s[s.split=='train'].reset_index(drop=True)
dev=load_phase(repo,'st3','dev'); g=dev.merge(s.loc[s.split=='val',keys+['k','n']],on=keys,validate='one_to_one')
anchor=pd.read_csv(anchor_path)
assert len(g)==len(dev)==len(anchor)==849 and not set(tr.painting)&set(dev.painting)
g=g.merge(anchor[keys+['p_positive']].rename(columns={'p_positive':'orig'}),on=keys,validate='one_to_one')
pa=pd.Index(np.unique(np.r_[tr.painting,g.painting])); la=pd.Index(sorted(tr.language.unique()))
pl=pa.get_indexer(tr.painting); ll=la.get_indexer(tr.language)
pde=pa.get_indexer(g.painting); lde=la.get_indexer(g.language)
K=np.zeros((len(pa),len(la))); N=np.zeros_like(K); K[pl,ll]=tr.k; N[pl,ll]=tr.n
pt=K/np.maximum(N,1); trainfold=pd.Series(pa).map(painting_folds(tr,n_splits=4,seed=42).set_index('painting').fold).fillna(-1).to_numpy()
vec={}; avail=[]
bank={'sig':'siglip2_frozen_features.npz','clip':'openclip_frozen_features.npz','dino':'dinov2_280_st2_features.npz','dino_b':'dinov2_base_st2_features.npz'}
for key,f in bank.items():
    z=np.load(f,allow_pickle=False)
    ix=pd.Index(z['paintings']).get_indexer(pa)
    avail.append(ix>=0)
    V=z['features'][np.maximum(ix,0)].astype(np.float64)
    V[ix<0]=0.
    vec[key]=V/np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-12)
eligible=np.logical_and.reduce(avail)
valid=(trainfold>=0)&eligible; test=(trainfold<0)&eligible

def contrast(P,Y,mask):
    m=mask.sum(1,keepdims=True)
    py=(Y-(Y*mask).sum(1,keepdims=True)/np.maximum(m,1))*mask
    px=(P-(P*mask).sum(1,keepdims=True)/np.maximum(m,1))*mask
    den_y=(py*py).sum(1); den_x=(px*px).sum(1)
    use=(m.ravel()>=3)&(den_y>1e-12)
    return ((px*py).sum(1)/np.sqrt(np.maximum(1e-14,den_x*den_y)))[use]

def fit(fit,hold,sim,temp,ridge,zscore):
    x=sim[np.ix_(hold,fit)]
    w=np.exp(np.clip((x-x.max(1,keepdims=True))/temp,-50,0))
    w/=w.sum(1,keepdims=True)
    Y,Nt=pt[fit],N[fit]
    nk=Nt.sum(0)
    mu=(Y*Nt).sum()/Nt.sum()
    lc=(Y*Nt).sum(0)/np.maximum(1,nk)-mu
    load=np.zeros((len(Y),1))
    for r in range(30):
       load=((Y-mu-lc)*Nt).sum(1,keepdims=True)/(Nt.sum(1,keepdims=True)+3)
       lc=((Y-mu-load)*Nt).sum(0)/(nk+8)
    resid=Y-mu-lc-load
    std=np.sqrt(((resid**2)*Nt).sum(0)/np.maximum(1,nk))
    rat=(w@(resid*Nt/np.maximum(std,.07)**zscore))/(w@Nt+ridge)
    return np.clip(mu+lc+w@load+rat*np.maximum(std,.07)**zscore,.01,.99)

def make(nms):
    sd=[]
    for k in nms:
      x=vec[k]-vec[k][valid].mean(0)
      x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10)
      sd.append(x@x.T)
    return np.mean(sd,axis=0)
# Unlike a pure prior, retrieval learns specific artwork-language residuals.
banks={'sig':make(['sig']),'all':make(['sig','clip','dino','dino_b']),'tc':make(['sig','dino_b'])}
a0=np.load(out/'oof_intermediate.npz',allow_pickle=False)
oof_base=a0['oof'][0,:len(tr)]
dev_base=a0['dev'][0]
OO=np.zeros_like(K); OO[pl,ll]=np.nan_to_num(oof_base)
c=[]
for bn,sim in banks.items():
 for temp in (.045,.08,.15,.25):
  for ridge in (.15,1.,4.):
   X=np.zeros_like(K)
   for f in range(4):
      it=valid&(trainfold!=f); ho=valid&(trainfold==f)
      X[ho]=fit(it,ho,sim,temp,ridge,1.)
   for blend in (.25,.5,.75,1):
      vv=((1-blend)*OO+blend*X)[valid]
      c.append((float(contrast(vv,pt[valid],N[valid]>0).mean()),bn,temp,ridge,blend))
c.sort(reverse=True)
score,bn,temp,reg,w=c[0]
base_oof_score=float(contrast(OO[valid],pt[valid],N[valid]>0).mean())
X=np.zeros_like(K)
for f in range(4):
  ho=valid&(trainfold==f)
  X[ho]=fit(valid&(trainfold!=f),ho,banks[bn],temp,reg,1.)
pp0=(1-w)*OO+w*X
fold_delta=[float(contrast(pp0[m],pt[m],N[m]>0).mean()-contrast(OO[m],pt[m],N[m]>0).mean()) for m in [valid&(trainfold==f) for f in range(4)]]
Y=np.zeros_like(K)
Y[test]=fit(valid,test,banks[bn],temp,reg,1.)
fitted=Y[pde,lde]
p=np.where(eligible[pde],np.clip(g.orig+w*(fitted-dev_base),1e-6,1-1e-6),g.orig)
old=st3_scores(g.assign(p_positive=g.orig))
new=st3_scores(g.assign(p_positive=p))
delta=(new['by_painting']-old['by_painting']).to_numpy()
ci=np.quantile(np.random.default_rng(585).choice(delta,(30000,len(delta)),replace=True).mean(1),[.025,.975])
r=dict(selection=[bn,temp,reg,w],train_oof_old=base_oof_score,train_oof_new=score,fold_delta=fold_delta,
       baseline_contrast=float(old['contrast']),candidate_contrast=float(new['contrast']),
       baseline_loss=float(old['log_loss']),candidate_loss=float(new['log_loss']),bootstrap95=ci.tolist(),
       eligible=len(delta),dev_rows=len(g),dev_paintings=g.painting.nunique(),train_oof_top=c[:5])
if new['contrast']>old['contrast']:
    f=out/'ST3_Development_Contraste_Voisins.zip'
    write_submission(f,'st3',dev,{'predictions.csv':g[keys].assign(p_positive=p)})
    validate_zip(f,'st3',dev)
    with ZipFile(f) as z:
      zp=pd.read_csv(z.open('predictions.csv')).merge(g[keys+['k','n']],on=keys,validate='one_to_one')
    assert np.isclose(st3_scores(zp)['contrast'],new['contrast'],atol=1e-12)
    r['candidate_zip']=str(f)
(out/'report_neighbors.json').write_text(json.dumps(r,indent=2,ensure_ascii=False))
print(json.dumps(r,indent=2))
