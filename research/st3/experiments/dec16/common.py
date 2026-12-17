"""Shared ST3 data layout and vote objectives for the December 16 experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from research.data import load_annotations, load_phase, sentiment_groups, painting_folds
from research.metrics import st3_scores
from research.submission import write_submission, validate_zip

def load_experiment():
    parser = argparse.ArgumentParser(description="Compare a Train-only ST3 refinement on Development.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--features", type=Path, required=True, help="Local frozen feature-bank directory")
    parser.add_argument("--incumbent-zip", type=Path, required=True,
                        help="Locally reproduced December 15 ST3 Development incumbent")
    parser.add_argument("--out", type=Path, required=True, help="Local results directory")
    args = parser.parse_args()
    root, repo, out = args.features.resolve(), args.repo_root.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    keys = ["painting", "language"]
    ann=load_annotations(repo)
    s=sentiment_groups(ann)
    tr=s[s.split=='train'].copy()
    alltr=sentiment_groups(ann[ann.split=='train'],min_votes=1)
    dv=load_phase(repo,'st3','dev')
    g=dv.merge(s.loc[s.split=='val',keys+['k','n']],on=keys,validate='one_to_one')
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
        z=np.load(root/f,allow_pickle=False)
        idx=pd.Index(z['paintings']).get_indexer(pa)
        vv.append(idx>=0)
        V=z['features'][np.maximum(idx,0)].astype(float)
        V[idx<0]=0.
        x[name]=V/np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-15)
    valid=(fold>=0)&np.logical_and.reduce(vv)
    devv=(fold<0)&np.logical_and.reduce(vv)
    F={'sig':x['sig'],'multi':np.column_stack([x['sig']*.55,x['clip']*.5,x['dino']*.45,x['dino_b']*.45])}
    print('extra train votes',int(N[(N>0)&(N<5)].sum()),'eligible lower-count groups',int(((N>0)&(N<5)).sum()),flush=True)
    validate_zip(args.incumbent_zip, "st3", dv)
    with ZipFile(args.incumbent_zip) as archive:
        baseline = pd.read_csv(archive.open("predictions.csv"))
    anchor = g[keys].merge(baseline, on=keys, validate="one_to_one").p_positive.to_numpy()
    assert len(anchor) == len(g)
    return SimpleNamespace(root=root, repo=repo, out=out, keys=keys, ann=ann, K=K, N=N, F=F, la=la, pa=pa,
                           dv=dv, g=g, anchor=anchor, valid=valid, devv=devv, fold=fold, pde=pde, lde=lde, pt=pt)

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

def covariance(K,N,p):
    # Partial out each painting's common residual; model only cultural contrasts.
    obs=K/np.maximum(N,1)
    W=np.sqrt(np.clip(N,0,5)/5)
    R=obs-p
    R=R-(R*W).sum(1,keepdims=True)/np.maximum(W.sum(1,keepdims=True),1)
    R*=W
    ov=(W>0).astype(float)
    co=ov.T@ov
    M=(R.T@R)/np.maximum(co,1)
    sd=np.sqrt(np.maximum(np.diag(M),1e-5))
    cor=M/sd[:,None]/sd[None,:]
    # Penalized stability on rare pairs; project to PSD, keep unit diagonal.
    cor*=co/(co+60)
    np.fill_diagonal(cor,1)
    ev,U=np.linalg.eigh(cor)
    cor=(U*np.maximum(ev,.08))@U.T
    D=np.sqrt(np.diag(cor))
    return cor/D[:,None]/D[None,:]

def fit2(X,Y,K,N,prec=None,C=.5,iw=1.2,start=None,extra=.7,wb=.35,saturate=False):
    l=N.shape[1]; d=X.shape[1]
    a=np.where(N>=5,1.,extra)
    if saturate:
       a=a*(1+np.maximum(N-5,0)/10)**(-.5)
    raw=(N*a).sum(0)+20.
    a=a*np.clip((raw.max()/raw)**wb,1.,2.)
    k=a*K; n=a*N; nn=n.sum()
    def unpack(t):
        return t[:l], t[l:l+d], t[l+d:].reshape(d,l)
    def pr(theta,X0):
        p,b,B=unpack(theta)
        return p+(X0@b)[:,None]+X0@B*iw
    def calc(theta):
        p,b,B=unpack(theta)
        z=pr(theta,X); w=expit(z)*n-k
        GN=B@prec if prec is not None else B
        reg=np.r_[p,b,GN.ravel()]
        g=(np.logaddexp(0,z)*n-k*z).sum()+.5/C*(theta@reg)
        v=np.r_[w.sum(0),X.T@w.sum(1),(X.T@w*iw).ravel()]+reg/C
        return g/nn,v/nn
    if start is None:
        start=np.zeros(l+d+d*l)
        start[:l]=logit((k.sum(0)+1)/(n.sum(0)+2))
    sol=minimize(calc,start,method='L-BFGS-B',jac=True,options={'maxiter':120,'ftol':5e-9,'gtol':9e-7,'maxcor':6})
    return expit(pr(sol.x,Y)),sol.x

