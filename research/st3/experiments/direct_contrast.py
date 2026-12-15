"""Use only images and language at inference, learning from train-painting vote distributions."""
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logit
from research.data import load_annotations, load_phase, painting_folds, sentiment_groups
from research.metrics import st3_scores
from research.submission import write_submission, validate_zip
from research.st3.experiments.layout import experiment_paths

root, out, repo, anchor_path = experiment_paths(__doc__)
keys=['painting','language']
s=sentiment_groups(load_annotations(repo)); tr=s[s.split=='train'].copy()
dev=load_phase(repo,'st3','dev'); g=dev.merge(s.loc[s.split=='val',keys+['k','n']],on=keys,validate='one_to_one')
anchor=pd.read_csv(anchor_path)
assert len(g)==len(dev)==len(anchor)==849 and not set(tr.painting)&set(dev.painting)
g=g.merge(anchor[keys+['p_positive']].rename(columns={'p_positive':'orig'}),on=keys,validate='one_to_one')
pa=pd.Index(np.unique(np.r_[tr.painting,g.painting])); la=pd.Index(sorted(tr.language.unique()))
pl=pa.get_indexer(tr.painting); ll=la.get_indexer(tr.language)
pde=pa.get_indexer(g.painting); lde=la.get_indexer(g.language)
K=np.zeros((len(pa),len(la))); N=np.zeros_like(K); K[pl,ll]=tr.k; N[pl,ll]=tr.n
pt=K/np.maximum(N,1); trainfold=pd.Series(pa).map(painting_folds(tr,n_splits=4,seed=42).set_index('painting').fold).fillna(-1).to_numpy()
vec={}
avail=[]
bank={'sig':'siglip2_frozen_features.npz','clip':'openclip_frozen_features.npz','dino':'dinov2_280_st2_features.npz','dino_b':'dinov2_base_st2_features.npz'}
for key,f in bank.items():
    z=np.load(f,allow_pickle=False)
    ix=pd.Index(z['paintings']).get_indexer(pa)
    avail.append(ix>=0)
    V=z['features'][np.maximum(ix,0)].astype(np.float64)
    V[ix<0]=0.
    vec[key]=V/np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-12)
eligible=np.logical_and.reduce(avail)
valid=(trainfold>=0)&eligible
test=eligible&(trainfold<0)
print('eligible train paintings',sum(valid),'eligible Development paintings',len(set(g.painting[eligible[pde]])),flush=True)
V=np.column_stack([vec['sig']*.6,vec['clip']*.45,vec['dino']*.45,vec['dino_b']*.45])
U=vec['sig']
def all_contrast(P,Y,mask):
    m=mask.sum(1,keepdims=True)
    py=(Y-(Y*mask).sum(1,keepdims=True)/np.maximum(m,1))*mask
    px=(P-(P*mask).sum(1,keepdims=True)/np.maximum(m,1))*mask
    den_y=(py*py).sum(1); den_x=(px*px).sum(1)
    use=(m.ravel()>=3)&(den_y>1e-12)
    return ((px*py).sum(1)/np.sqrt(np.maximum(1e-14,den_x*den_y)))[use]

def fit(X,K,N,alpha,C=1.,start=None):
    d,l=X.shape[1],N.shape[1]
    mk=N>0
    y=K/np.maximum(N,1)
    nn=N.sum()
    m=mk.sum(1,keepdims=True)
    mc=np.maximum(m,1)
    yc=(y-(y*mk).sum(1,keepdims=True)/mc)*mk
    ye=(yc**2).sum(1)
    use=(ye>1e-12)&(m.ravel()>=3)
    nc=use.sum()
    def z(p):
        return p[:l]+(X@p[l:l+d])[:,None]+X@p[l+d:].reshape(d,l)
    def fn(p):
        x=z(p)
        q=expit(x)
        loss=(np.logaddexp(0,x)*N-K*x).sum()/nn
        grad=(q*N-K)/nn
        if alpha>0:
            xc=(q-(q*mk).sum(1,keepdims=True)/mc)*mk
            xe=(xc**2).sum(1)
            den=np.sqrt(np.maximum(1e-15,ye*(xe+1e-5)))
            ss=(xc*yc).sum(1)/den
            loss-=alpha*ss[use].mean()
            der=(yc/den[:,None]-(ss/(xe+1e-5))[:,None]*xc)*use[:,None]
            grad-=alpha/nc*der*q*(1-q)
        # equivalent sparse-L2 form if alpha=0; smaller intercept shrinkage
        rr=1/(C*nn)
        coef=p.copy()
        coef[:l]*=.25
        loss+=.5*rr*(p@coef)
        return loss,np.r_[grad.sum(0),X.T@grad.sum(1),(X.T@grad).ravel()]+rr*coef
    ini=np.zeros(l+d+d*l) if start is None else start
    if start is None:
        ini[:l]=logit((K.sum(0)+1)/(N.sum(0)+2))
    sol=minimize(fn,ini,jac=True,method='L-BFGS-B',options=dict(maxiter=190,gtol=5e-7,ftol=2e-9,maxcor=6))
    return sol.x

def pred(X,p):
    d,l=X.shape[1],len(la)
    return expit(p[:l]+(X@p[l:l+d])[:,None]+X@p[l+d:].reshape(d,l))

models={'sig_votes':(U,0,.3), 'ensemble_votes':(V,0,.7),
        'ensemble_contrast15':(V,.15,.7),'ensemble_contrast30':(V,.30,.7),
        'ensemble_contrast60':(V,.60,.7),'ensemble_contrast30_shrink':(V,.3,.22)}
oof={k:np.zeros_like(K) for k in models}
dvs={}
for f in (*range(4),-1):
    ti=valid&(trainfold!=f)
    hi=valid&(trainfold==f) if f>=0 else test
    p0=None
    for model,(X,alpha,C) in models.items():
        p=fit(X[ti],K[ti],N[ti],alpha,C,p0 if model.startswith('ensemble_contrast') else None)
        if model=='ensemble_votes':p0=p
        P=pred(X[hi],p)
        if f>=0:
            oof[model][hi]=P
            sc=all_contrast(P,pt[hi],N[hi]>0).mean()
            print('fold',f,model,round(float(sc),6),flush=True)
        else:
            allp=pred(X,p)
            dvs[model]=allp[pde,lde]
    if f>=0:
        np.savez(out/'direct_oof_partial.npz',**oof)
bl=oof['sig_votes']
cand={}
for m in models:
    if m=='sig_votes':continue
    for w in (.25,.5,.75,1):
        P=(1-w)*bl+w*oof[m]
        score=float(all_contrast(P[valid],pt[valid],N[valid]>0).mean())
        cand[m,w]=score
pick,w=max(cand,key=cand.get)
selected=(1-w)*bl+w*oof[pick]
fold_delta=[float(all_contrast(selected[valid&(trainfold==f)],pt[valid&(trainfold==f)],N[valid&(trainfold==f)]>0).mean()-all_contrast(bl[valid&(trainfold==f)],pt[valid&(trainfold==f)],N[valid&(trainfold==f)]>0).mean()) for f in range(4)]
old=st3_scores(g.assign(p_positive=g.orig))
pr=np.where(eligible[pde],np.clip(g.orig+w*(dvs[pick]-dvs['sig_votes']),1e-6,1-1e-6),g.orig)
new=st3_scores(g.assign(p_positive=pr))
d=(new['by_painting']-old['by_painting']).to_numpy()
ci=np.quantile(np.random.default_rng(551).choice(d,(30000,len(d)),replace=True).mean(1),[.025,.975])
r=dict(selection=pick,weight=w,train_oof_old=float(all_contrast(bl[valid],pt[valid],N[valid]>0).mean()),train_oof_new=cand[pick,w],
       fold_delta=fold_delta,baseline_contrast=float(old['contrast']),candidate_contrast=float(new['contrast']),
       baseline_loss=float(old['log_loss']),candidate_loss=float(new['log_loss']),bootstrap95=ci.tolist(),eligible=len(d),
       reused_rows=int((~eligible[pde]).sum()),dev_rows=len(g),dev_paintings=g.painting.nunique(),
       train_oof_top=[(n,a,s) for (n,a),s in sorted(cand.items(),key=lambda t:-t[1])[:8]])
if new['contrast']>old['contrast']:
    path=out/'ST3_Development_Contraste_Direct.zip'
    write_submission(path,'st3',dev,{'predictions.csv':g[keys].assign(p_positive=pr)})
    validate_zip(path,'st3',dev)
    with ZipFile(path) as z:
        again=pd.read_csv(z.open('predictions.csv')).merge(g[keys+['k','n']],validate='one_to_one',on=keys)
    assert np.isclose(st3_scores(again)['contrast'],new['contrast'],atol=1e-12)
    r['candidate_zip']=str(path)
(out/'report_direct.json').write_text(json.dumps(r,indent=2,ensure_ascii=False))
print(json.dumps(r,indent=2),flush=True)
