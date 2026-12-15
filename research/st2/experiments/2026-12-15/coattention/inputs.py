"""Train-fitted feature adapter for the bidirectional-attention experiment."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'reproduce'))
from common import tr,dev,allg,folds,ci,score,lg,xi,items,lang,il,KEYS,SCENARIO,TARGET,simulate,subset
torch.set_num_threads(int(os.environ.get('NET_THREADS','4')))
torch.set_num_interop_threads(1)
ids=items
ix=xi
li=il

def t(x): return torch.as_tensor(x,dtype=torch.float32)

def prepare(fit):
    ii=np.array([ix[p] for p in sorted(fit.painting.unique())])
    result={}
    for label,f in [('clip','openclip_frozen_features.npz'),('siglip','siglip2_frozen_features.npz'),('dino','dinov2_st2_features.npz')]:
        a=np.load(f,allow_pickle=False)
        v=pd.DataFrame(a['features'],index=a['paintings']).reindex(ids).to_numpy(dtype='float32')
        ok=np.isfinite(v).all(1)
        p=PCA(n_components=48,whiten=True,svd_solver='randomized',random_state=42)
        p.fit(v[ii[ok[ii]]]); out=np.zeros((len(v),48),np.float32)
        out[ok]=np.clip(p.transform(v[ok]),-5,5);result[label]=out
    return result

def arrays(fit,s,training=False):
    idx=pd.MultiIndex.from_frame(s.targets[SCENARIO].drop_duplicates().sort_values(SCENARIO))
    values=s.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(index=idx,columns=lang).to_numpy()
    seen=np.isfinite(values); ip=np.array([ix[p] for p,z in idx])
    a=np.nan_to_num(values)
    q=fit.assign(fr=fit.p_positive.round(6))
    agg=q.groupby(['language','fr']).n.agg(['sum','count'])
    pool=q.groupby('fr').n.mean()
    lmn=q.groupby('language').n.mean()
    src=s.sources.assign(fr=s.sources.source_p_positive.round(6))
    v=agg.reindex(pd.MultiIndex.from_arrays([src.source_language,src.fr])).fillna(0)
    base=src.fr.map(pool).fillna(src.source_language.map(lmn)).fillna(q.n.mean()).to_numpy()
    src=src.assign(conf=(v['sum'].to_numpy()+6*base)/(v['count'].to_numpy()+6))
    c=src.pivot(index=SCENARIO,columns='source_language',values='conf').reindex(index=idx,columns=lang)
    c=np.clip(np.log(c.to_numpy()/5),-1.3,1.3)
    labels=None
    if training:
        k=s.targets.pivot(index=SCENARIO,columns='target_language',values='k').reindex(index=idx,columns=lang).fillna(0).to_numpy()
        n=s.targets.pivot(index=SCENARIO,columns='target_language',values='n').reindex(index=idx,columns=lang).fillna(0).to_numpy()
        assert not (seen&(n>0)).any()
        labels=(t(k),t(n))
    return ip,t(a),t(seen),t(np.nan_to_num(c)),idx,labels
