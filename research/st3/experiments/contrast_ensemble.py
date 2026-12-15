"""ST3 painting-disjoint OOF selection, exact-key Development verification."""
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from research.data import load_annotations, load_phase, painting_folds, sentiment_groups
from research.metrics import st3_scores
from research.submission import write_submission, validate_zip

from research.st3.experiments.layout import experiment_paths

root, out, repo, anchor_path = experiment_paths(__doc__)
keys=['painting','language']
a=load_annotations(repo)
s=sentiment_groups(a)
t=s.loc[s.split=='train'].reset_index(drop=True)
dev=load_phase(repo,'st3','dev')
g=dev.merge(s.loc[s.split=='val',keys+['k','n']],on=keys,validate='one_to_one')
assert len(g)==len(dev)==849 and set(t.painting).isdisjoint(g.painting)
original=pd.read_csv(anchor_path)
g=g.merge(original[keys+['p_positive']].rename(columns={'p_positive':'anchor'}),on=keys,validate='one_to_one')
assert len(g)==849
full=pd.concat([t,g],ignore_index=True)
names=pd.Index(full.painting.unique())
pi=names.get_indexer(full.painting)
langs=pd.Index(sorted(t.language.unique()))
li=langs.get_indexer(full.language)
assert np.min(li)==0
L=len(langs)
K=full.k.to_numpy()
N=full.n.to_numpy()
nt=len(t)
isd=np.arange(len(full))>=nt
fspec={'sig':'siglip2_frozen_features.npz','clip':'openclip_frozen_features.npz','dino':'dinov2_st2_features.npz','dino_hi':'dinov2_280_st2_features.npz','dino_b':'dinov2_base_st2_features.npz','pal':'st2_palette_features.npz','concept':'clip_semantic_st2_features.npz'}
F={}
have={}
for n,f in fspec.items():
    z=np.load(root/f,allow_pickle=False)
    idx=pd.Index(z['paintings']).get_indexer(names)
    have[n]=idx>=0
    f=z['features'][np.maximum(idx,0)].astype(np.float64)
    f[idx<0]=0
    if n not in ('pal','concept'):
        f=f/np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1e-10)
    F[n]=f
common=np.logical_and.reduce([have[k] for k in F])
valid=common[pi]
print('training full / fit:',nt,int((valid&~isd).sum()),'dev full / candidates:',len(g),int((valid&isd).sum()),flush=True)
foldmap=painting_folds(t,n_splits=4,seed=42).set_index('painting').fold
folds=full.painting.map(foldmap).fillna(-1).to_numpy(int)

def design(f,sw,iw):
    x=f[pi]
    rows=np.arange(len(full))
    language=sparse.csr_matrix((np.ones(len(full)),(rows,li)),shape=(len(full),L))
    n=x.shape[-1]
    lint=sparse.csr_matrix((x.ravel(),(np.repeat(rows,n),(li[:,None]*n+np.arange(n)).ravel())),shape=(len(full),L*n))
    return sparse.hstack((language,sparse.csr_matrix(x*sw),lint*iw),format='csr')

def fit(A, tr, C, weighted=False, base=None):
    X=A[tr]
    y=K[tr].astype(float)
    n=N[tr].astype(float)
    b=0. if base is None else base[tr]
    w=1. if weighted is False else weighted
    y=y*w
    n=n*w
    Creg=1/C
    def fn(p):
        z=X@p+b
        return np.sum(n*np.logaddexp(0,z)-y*z)+.5*Creg*(p@p), X.T@(n*expit(z)-y)+Creg*p
    sol=minimize(fn,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',
                 options={'maxiter':180,'ftol':5e-10,'gtol':5e-5,'maxcor':8})
    return A@sol.x + (0. if base is None else base)

def contrast_array(idx,p):
    target=(K[idx]/N[idx])
    pp=pi[idx]
    c=np.bincount(pp,minlength=len(names))
    sy=np.bincount(pp,weights=target,minlength=len(names))
    sx=np.bincount(pp,weights=p,minlength=len(names))
    ny=np.bincount(pp,weights=target**2,minlength=len(names))-sy**2/np.maximum(1,c)
    nx=np.bincount(pp,weights=p**2,minlength=len(names))-sx**2/np.maximum(1,c)
    cross=np.bincount(pp,weights=target*p,minlength=len(names))-sy*sx/np.maximum(1,c)
    mask=(c>=3)&(ny>1e-12)
    return np.divide(cross,np.maximum(1e-12,np.sqrt(np.maximum(0,nx*ny))))[mask]

def loss(idx,p):
    z=np.clip(p,.01,.99)
    v=-(K[idx]*np.log2(z)+(N[idx]-K[idx])*np.log2(1-z))/N[idx]
    gb=pd.DataFrame({'v':v,'l':li[idx]}).groupby('l').v.agg(['size','mean'])
    return float(gb.loc[gb['size']>=20,'mean'].mean())

cfgs=[
 ('sig',('sig',),.3,1.,1.),
 ('sig_weak',('sig',),.15,1.,.7),
 ('sig_strong',('sig',),.6,1.,1.6),
 ('clip',('clip',),.3,1.,1.),
 ('dino',('dino',),.3,1.,1.),
 ('dino_b',('dino_b',),.3,1.,1.),
 ('sigclip',('sig','clip'),.3,1.,1.),
 ('sigclipdino',('sig','clip','dino_hi'),.3,1.,1.),
 ('sigdino',('sig','dino','dino_hi','dino_b'),.3,1.,1.),
 ('allsig',('sig','sig','clip','dino','dino_hi','dino_b'),.6,1.,1.4),
 ('sig_inter',('sig',),.3,.5,1.8),
 ('sigdino_inter',('sig','dino_hi'),.3,.5,1.8),
]
vtrain=valid&~isd
base='sig'
oof={}
devpred={}
for nam,feat,c,sw,iw in cfgs:
    XX=np.concatenate([F[k] for k in feat],axis=1)/np.sqrt(len(feat))
    A=design(XX,sw,iw)
    pp=np.full(len(full),np.nan)
    for f in range(4):
       tr=vtrain&(folds!=f)
       te=vtrain&(folds==f)
       z=fit(A,tr,c)
       pp[te]=expit(z[te])
    oof[nam]=pp
    devpred[nam]=expit(fit(A,vtrain,c)[isd])
    print(nam,'OOF',contrast_array(vtrain,pp[vtrain]).mean(),
       'contrast fold',[round(float(contrast_array(vtrain&(folds==f),pp[vtrain&(folds==f)]).mean()),5) for f in range(4)],flush=True)
    del A
    np.savez(out/'oof_intermediate.npz',names=np.array(list(oof)),oof=np.stack(list(oof.values())),dev=np.stack(list(devpred.values())),**{'valid':valid})
print('candidate fitting complete',flush=True)

def select(oof, devpred):
    # Once committed, rank by TRAIN OOF only; Dev never informs selection.
    candidates={}
    oof['vision_three']=np.mean([oof[i] for i in ['sig','clip','dino_b']],axis=0)
    devpred['vision_three']=np.mean([devpred[i] for i in ['sig','clip','dino_b']],axis=0)
    oof['fusion_three']=np.mean([oof[i] for i in ['sigdino','sigclip','allsig']],axis=0)
    devpred['fusion_three']=np.mean([devpred[i] for i in ['sigdino','sigclip','allsig']],axis=0)
    for nam in oof:
       if nam=='sig':continue
       for w in (.25,.50,.75,1):
          po=(1-w)*oof['sig']+w*oof[nam]
          cs=contrast_array(vtrain,po[vtrain])
          candidates[(nam,w)]=(float(cs.mean()), loss(vtrain,po[vtrain]))
    nam,w=max(candidates,key=lambda q:candidates[q][0])
    base_oof=oof['sig']
    use_oof=(1-w)*base_oof+w*oof[nam]
    base_dev=g.anchor.to_numpy()
    dd=devpred[nam]-devpred['sig']
    # Apply the contrast correction measured relative to the compatible-CV SigLIP anchor.
    pred_dev=np.where(valid[isd],np.clip(base_dev+w*dd,1e-6,1-1e-6),base_dev)
    old=st3_scores(g.assign(p_positive=base_dev))
    new=st3_scores(g.assign(p_positive=pred_dev))
    delta=(new['by_painting']-old['by_painting']).to_numpy()
    rng=np.random.default_rng(1197)
    ci=np.quantile(rng.choice(delta,size=(20000,len(delta)),replace=True).mean(axis=1),[.025,.975])
    train_delta=[]
    for f in range(4):
       te=vtrain&(folds==f)
       train_delta.append(float(contrast_array(te,use_oof[te]).mean()-contrast_array(te,base_oof[te]).mean()))
    report=dict(selection=nam,weight=w,train_oof_old=float(contrast_array(vtrain,base_oof[vtrain]).mean()), train_oof_new=candidates[nam,w][0],
                train_fold_delta=train_delta,eligible=len(delta),dev_rows=len(g),dev_paintings=g.painting.nunique(),
                baseline_contrast=float(old['contrast']),candidate_contrast=float(new['contrast']),
                baseline_loss=float(old['log_loss']),candidate_loss=float(new['log_loss']),bootstrap95=ci.tolist(),
                candidate_reuses_baseline_rows=int((~valid[isd]).sum()),missing_images=g.loc[~valid[isd],'painting'].unique().tolist(),
                train_oof_top=[(n,a,s,l) for (n,a),(s,l) in sorted(candidates.items(),key=lambda i:-i[1][0])[:8]])
    df=g[keys].assign(p_positive=pred_dev)
    filename=out/'ST3_Development_Contraste_Visuel.zip'
    if new['contrast']>old['contrast']:
       write_submission(filename,'st3',dev,{'predictions.csv':df})
       validate_zip(filename,'st3',dev)
       with ZipFile(filename) as z:
          zp=pd.read_csv(z.open('predictions.csv')).merge(g[keys+['k','n']],on=keys,validate='one_to_one')
       assert np.isclose(st3_scores(zp)['contrast'],new['contrast'],atol=1e-12)
       report['candidate_zip']=str(filename)
    (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2),flush=True)

select(oof,devpred)
