"""Data adapters for official ArtEmotion-28; local caches and predictions are not distributed."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit, logit, softmax

REPO=Path(os.environ.get('ARTEMOTION_REPO','repo')).expanduser().resolve()
sys.path.insert(0,str(REPO))
from research.data import KEYS
from research.metrics import st2_scores,vote_log_loss
from research.st2.model import TARGET,SCENARIO,Scenarios,simulate,from_phase

for name in ('st2dec15pm','st2dec15night'):
    Path(name).mkdir(exist_ok=True)
allg=pd.read_csv(REPO/'tables/multilingual/dataset_eligible_group_votes.csv')
tr=allg.loc[allg.split.eq('train')].copy()
devraw=pd.read_csv(REPO/'phase_inputs/dev/st2_test.csv')
dev=from_phase(devraw)
folds=pd.read_csv(REPO/'results/original-st2/painting_folds.csv')
lang=sorted(tr.language.unique())
items=sorted(set(tr.painting)|set(devraw.painting))
xi={p:i for i,p in enumerate(items)}
il={l:i for i,l in enumerate(lang)}
assert set(tr.painting).isdisjoint(devraw.painting)

def lg(x):
    return logit(np.clip(x,.01,.99))

def initial_predictions():
    a=pd.read_csv('ST2_Development_DINO_Adapte_0.69265.zip').rename(columns={'p_positive':'anchor'})
    o=pd.read_csv('st2_dino_rank8_anchor_oof.csv.gz')
    return a,o

def subset(s,t):
    return Scenarios(s.sources.loc[s.sources.painting.isin(t)],s.targets.loc[s.targets.painting.isin(t)],s.triples)

def score(o,p):
    return st2_scores(o.assign(p_positive=p))['log_loss']

def ci(o,p,q):
    d=vote_log_loss(o.k,o.n,p)-vote_log_loss(o.k,o.n,q)
    pivot=o.assign(delta=d).pivot(index='painting',columns=['target_language','source_language'],values='delta')
    a=pivot.to_numpy()
    b=np.random.default_rng(871).multinomial(len(a),np.ones(len(a))/len(a),6000)
    n=b@np.isfinite(a)
    sums=b@np.nan_to_num(a)
    av=np.divide(sums,n,out=np.full_like(sums,np.nan),where=n>0)
    labs=pivot.columns.get_level_values(0)
    return np.quantile(np.nanmean(np.column_stack([np.nanmean(av[:,labs==l],axis=1) for l in labs.unique()]),axis=1),[.025,.975]).tolist()

def reference_kernel():
    def bank(fname):
        z=np.load(fname,allow_pickle=False)
        x=pd.DataFrame(z['features'],index=z['paintings']).reindex(items).to_numpy(dtype='float32')
        m=np.isfinite(x).all(1)
        x=np.nan_to_num(x)
        x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-6)
        return np.exp(5*(x@x.T-1))*(m[:,None]&m[None,:])
    return .40*bank('siglip2_frozen_features.npz')+.40*bank('openclip_frozen_features.npz')+.20*bank('dinov2_st2_features.npz')

def official_train_counts():
    a=pd.read_csv(REPO/'annotations/artelingo28_train_val.csv',usecols=['split','painting','language','emotion'])
    pos={'amusement','awe','contentment','excitement'}
    a=a.loc[a.split.eq('train')&a.painting.isin(tr.painting)&a.emotion.isin(pos|{'anger','disgust','fear','sadness'})].copy()
    assert set(a.painting).isdisjoint(dev.targets.painting)
    a['pos']=a.emotion.isin(pos)
    return a.groupby(['painting','language']).pos.agg(k='sum',n='size').reset_index()
