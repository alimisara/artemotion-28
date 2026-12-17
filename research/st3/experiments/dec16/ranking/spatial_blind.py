"""Apply locked ST3 spatial correction to a phase-matched calibrated anchor."""
import argparse
from pathlib import Path
import json
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
import pandas as pd
from research.data import load_phase, sentiment_groups, KEYS
from research.submission import validate_zip, write_submission
from research.st3.experiments.dec16.common import fit2
from research.st3.experiments.dec16.ranking.spatial import base_setup, spatial_features

def predict(repo, root, phase, anchor_path):
    pairs=load_phase(repo,'st3',phase)
    keys=KEYS['st3']
    validate_zip(anchor_path,'st3',pairs)
    with ZipFile(anchor_path) as archive:
        anchor=pairs[keys].merge(pd.read_csv(archive.open('predictions.csv')),on=keys,validate='one_to_one').p_positive.to_numpy()
    raw=pd.read_csv(repo/'annotations/artelingo28_train_val.csv',usecols=['split','painting','language','emotion'],keep_default_na=False)
    train=sentiment_groups(raw[raw.split.eq('train')],min_votes=1)
    if set(train.painting)&set(pairs.painting):
        raise ValueError('Training/phase painting overlap')
    pa=pd.Index(np.unique(np.r_[train.painting,pairs.painting]))
    la=pd.Index(sorted(train.language.unique()))
    K=np.zeros((len(pa),len(la))); N=np.zeros_like(K)
    ti,tl=pa.get_indexer(train.painting),la.get_indexer(train.language)
    K[ti,tl]=train.k; N[ti,tl]=train.n
    masks=[]; x={}
    for n,f in [('sig','siglip2_frozen_features.npz'),('clip','openclip_frozen_features.npz'),
                ('dino','dinov2_280_st2_features.npz'),('dino_b','dinov2_base_st2_features.npz')]:
        with np.load(root/f,allow_pickle=False) as z:
            idx=pd.Index(z['paintings']).get_indexer(pa)
            V=z['features'][np.maximum(idx,0)].astype(float)
        masks.append(idx>=0); V[idx<0]=0
        x[n]=V/np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-15)
    full=np.logical_and.reduce(masks)
    T=pa.isin(train.painting)&full
    e=SimpleNamespace(F={'sig':x['sig'],'multi':np.column_stack([x['sig']*.55,x['clip']*.5,x['dino']*.45,x['dino_b']*.45])},K=K,N=N,la=la)
    with np.load(root/'dinov2_st2_spatial_features.npz',allow_pickle=False) as z:
        idx=pd.Index(z['paintings']).get_indexer(pa)
        R=z['patch_mean'][np.maximum(idx,0)].astype(float)
    R[idx<0]=0
    if R.shape[1:]!=(9,384) or not (idx[T]>=0).all():
        raise ValueError('Incomplete spatial training features')
    X,q,_,prec,_=base_setup(e,T)
    F=np.column_stack([X,spatial_features(R,T,'spatial',.32)])
    q2,_=fit2(F[T],F,K[T],N[T],prec=prec)
    ip,il=pa.get_indexer(pairs.painting),la.get_indexer(pairs.language)
    use=full[ip]&(idx[ip]>=0)&(il>=0)
    p=anchor.copy()
    p[use]=np.clip(anchor[use]+.20*(.75*(q2-q)[ip[use],il[use]]),1e-6,1-1e-6)
    return pairs,pairs[keys].assign(p_positive=p), {'rows':len(pairs),'fallback':int((~use).sum()),'train_paintings':int(T.sum())}

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for f in ['repo','features','anchor']: ap.add_argument('--'+f,type=Path,required=True)
    ap.add_argument('--phase',choices=['dev','test'],required=True)
    o=ap.add_mutually_exclusive_group(required=True)
    o.add_argument('--output',type=Path)
    o.add_argument('--compare-development',type=Path)
    a=ap.parse_args()
    if a.compare_development and a.phase!='dev': ap.error('Parity checks only on Development')
    pairs, rows, stats=predict(a.repo,a.features,a.phase,a.anchor)
    if a.output:
        write_submission(a.output,'st3',pairs,{'predictions.csv':rows})
        validate_zip(a.output,'st3',pairs)
    else:
        validate_zip(a.compare_development,'st3',pairs)
        with ZipFile(a.compare_development) as z:
            other=pd.read_csv(z.open('predictions.csv'))
        j=rows.merge(other,on=KEYS['st3'],validate='one_to_one')
        diff=np.abs(j.p_positive_x-j.p_positive_y)
        assert len(j)==len(pairs)
        np.testing.assert_allclose(j.p_positive_x,j.p_positive_y,atol=1e-12,rtol=0)
        stats['max_abs_dev_difference']=float(diff.max())
    print(json.dumps(stats,sort_keys=True))
