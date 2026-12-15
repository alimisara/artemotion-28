"""Test official Train groups below scoring threshold; no extra labels or metadata."""
from pathlib import Path
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from research.data import load_annotations,load_phase,sentiment_groups,painting_folds
from research.metrics import st3_scores
from research.submission import write_submission,validate_zip
from research.st3.experiments.layout import experiment_paths

root, out, repo, anchor_path = experiment_paths(__doc__)
keys=['painting','language']
ann=load_annotations(repo)
s=sentiment_groups(ann)
tr=s[s.split=='train'].copy()
alltr=sentiment_groups(ann[ann.split=='train'],min_votes=1)
dv=load_phase(repo,'st3','dev')
g=dv.merge(s.loc[s.split=='val',keys+['k','n']],on=keys,validate='one_to_one')
g=g.merge(pd.read_csv(anchor_path)[keys+['p_positive']].rename(columns={'p_positive':'orig'}),on=keys,validate='one_to_one')
assert len(g)==len(dv)==849 and not set(alltr.painting)&set(dv.painting)
pa=pd.Index(np.unique(np.r_[alltr.painting,g.painting])); la=pd.Index(sorted(alltr.language.unique()))
pi=pa.get_indexer(alltr.painting); li=la.get_indexer(alltr.language)
assert np.min(pi)>=0
pde=pa.get_indexer(g.painting); lde=la.get_indexer(g.language)
K=np.zeros((len(pa),len(la))); N=np.zeros_like(K); K[pi,li]=alltr.k; N[pi,li]=alltr.n
pt=K/np.maximum(N,1)
fold=pd.Series(pa).map(painting_folds(alltr,n_splits=4,seed=42).set_index('painting').fold).fillna(-1).to_numpy()
vv=[]; x={}
for name,f in [('sig','siglip2_frozen_features.npz'),('clip','openclip_frozen_features.npz'),('dino','dinov2_280_st2_features.npz'),('dino_b','dinov2_base_st2_features.npz')]:
    z=np.load(f,allow_pickle=False)
    idx=pd.Index(z['paintings']).get_indexer(pa)
    vv.append(idx>=0)
    V=z['features'][np.maximum(idx,0)].astype(float)
    V[idx<0]=0.
    x[name]=V/np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-15)
valid=(fold>=0)&np.logical_and.reduce(vv)
devv=(fold<0)&np.logical_and.reduce(vv)
F={'sig':x['sig'],'multi':np.column_stack([x['sig']*.55,x['clip']*.5,x['dino']*.45,x['dino_b']*.45])}
print('extra train votes',int(N[(N>0)&(N<5)].sum()),'eligible lower-count groups',int(((N>0)&(N<5)).sum()),flush=True)
def contrast(P,Y,mask):
    m=np.maximum(1,mask.sum(1,keepdims=True))
    py=(Y-(Y*mask).sum(1,keepdims=True)/m)*mask
    px=(P-(P*mask).sum(1,keepdims=True)/m)*mask
    dy=(py*py).sum(1); dx=(px*px).sum(1)
    use=(m.ravel()>=3)&(dy>1e-12)
    return ((px*py).sum(1)/np.sqrt(np.maximum(1e-14,dx*dy)))[use]

def fit(X,Y,K,N,C,sw=1,iw=1,wb=0.,extra=0.):
    l=N.shape[1]; d=X.shape[1]
    a=np.where(N>=5,1.,extra)
    if wb:
        raw=(N*a).sum(0)+20.
        a=a*np.clip((raw.max()/raw)**wb,1.,2.)
    k=a*K; n=a*N
    nn=n.sum()
    def calc(theta):
        p=theta[:l]; b=theta[l:l+d]; B=theta[l+d:].reshape(d,l)
        z=p+(X@b)[:,None]*sw+X@B*iw
        w=expit(z)*n-k
        reg=theta.copy()
        g=(np.logaddexp(0,z)*n-k*z).sum()+.5/C*(theta@reg)
        v=np.r_[w.sum(0),X.T@w.sum(1)*sw,(X.T@w*iw).ravel()]+reg/C
        return g/nn,v/nn
    start=np.zeros(l+d+d*l)
    start[:l]=logit((k.sum(0)+1)/(n.sum(0)+2))
    sol=minimize(calc,start,method='L-BFGS-B',jac=True,options={'maxiter':120,'ftol':5e-9,'gtol':9e-7,'maxcor':6})
    p=sol.x[:l]; b=sol.x[l:l+d]; B=sol.x[l+d:].reshape(d,l)
    return expit(p+(Y@b)[:,None]*sw+Y@B*iw)

cfg={'sig_control':('sig',.3,1.,1.,0.,0.), 'sig_extra_half':('sig',.3,1.,1.,0.,.5),
     'sig_extra_full':('sig',.3,1.,1.,0.,1.), 'sig_extra_reweight':('sig',.3,1.,1.,.35,1.),
     'multi_extra':('multi',.5,1.,1.2,0.,.7),'multi_extra_reweight':('multi',.5,1.,1.2,.35,.7)}
O={nm:np.zeros_like(K) for nm in cfg}
for f in range(4):
    tf=valid&(fold!=f); hf=valid&(fold==f)
    for nm,(feat,*m) in cfg.items():
       P=fit(F[feat][tf],F[feat][hf],K[tf],N[tf],*m)
       O[nm][hf]=P
       print(f,nm,float(contrast(P,pt[hf],N[hf]>=5).mean()),flush=True)
b=O['sig_control']
bc=float(contrast(b[valid],pt[valid],N[valid]>=5).mean())
opt=[]
for nm in cfg:
    if nm=='sig_control':continue
    for w in (.25,.5,.75,1.):
       v=(1-w)*b+w*O[nm]
       opt.append((float(contrast(v[valid],pt[valid],N[valid]>=5).mean()),nm,w))
opt.sort(reverse=True)
cs,nm,w=opt[0]
bp=fit(F['sig'][valid],F['sig'],K[valid],N[valid],*cfg['sig_control'][1:])[pde,lde]
fp=fit(F[cfg[nm][0]][valid],F[cfg[nm][0]],K[valid],N[valid],*cfg[nm][1:])[pde,lde]
q=np.where(devv[pde],np.clip(g.orig+w*(fp-bp),1e-6,1-1e-6),g.orig)
old=st3_scores(g.assign(p_positive=g.orig)); new=st3_scores(g.assign(p_positive=q))
d=(new['by_painting']-old['by_painting']).to_numpy()
c=np.quantile(np.random.default_rng(867).choice(d,(30000,len(d)),replace=True).mean(1),[.025,.975])
P=(1-w)*b+w*O[nm]
fd=[float(contrast(P[h],pt[h],N[h]>=5).mean()-contrast(b[h],pt[h],N[h]>=5).mean()) for h in [valid&(fold==f) for f in range(4)]]
r=dict(selection=nm,weight=w,train_oof_old=bc,train_oof_new=cs,fold_delta=fd,
       baseline_contrast=float(old['contrast']),candidate_contrast=float(new['contrast']),baseline_loss=float(old['log_loss']),
       candidate_loss=float(new['log_loss']),bootstrap95=c.tolist(),eligible=len(d),dev_rows=len(g),dev_paintings=g.painting.nunique(),
       train_oof_top=opt[:7])
if new['contrast']>old['contrast']:
    p=out/'ST3_Development_Votes_Train.zip'
    write_submission(p,'st3',dv,{'predictions.csv':g[keys].assign(p_positive=q)})
    validate_zip(p,'st3',dv)
    with ZipFile(p) as z:
        d0=pd.read_csv(z.open('predictions.csv')).merge(g[keys+['k','n']],on=keys,validate='one_to_one')
    assert np.isclose(st3_scores(d0)['contrast'],new['contrast'],atol=1e-12)
    r['candidate_zip']=str(p)
(out/'report_extra_votes.json').write_text(json.dumps(r,indent=2))
print(json.dumps(r,indent=2))
