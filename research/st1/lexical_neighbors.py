"""ST1 train-only lexical nearest-neighbour evidence added to the .56560 model."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer, HashingVectorizer
from sklearn.preprocessing import normalize
from research.st1.tfidf_variants import Corpus,VisualBank,TextFeatures,normalize_text
from research.st1.visual_interaction import anchor,train_model,select_pair_ids,save_variant
from research.st1.dec16_language_calibration import bootstrap,decoy_eval

KVALUES=(8,24,48)
VIEWS=("hybrid","word")
CANDIDATES=tuple((v,k) for v in VIEWS for k in KVALUES)


class NeighborText(TextFeatures):
    def __init__(self,c,cache=None):
        if cache is None:
            super().__init__(c)
            return
        # Public runner regenerates the matrices by default. Historical local
        # cache is optional, with dimensions and independent hash checks.
        self.c=c
        strings=list(dict.fromkeys(map(normalize_text,pd.concat([c.train.caption,c.dev.caption,c.phase.caption],ignore_index=True))))
        lut={s:i for i,s in enumerate(strings)}
        self.ti,self.di,self.pi=[np.array([lut[normalize_text(s)] for s in f.caption]) for f in (c.train,c.dev,c.phase)]
        self.raw=[sparse.load_npz(cache/f"grams{j}.npz") for j in range(2)]
        checks=np.unique(np.r_[np.arange(21),np.random.default_rng(790).integers(0,len(strings),128)])
        hv=[HashingVectorizer(analyzer="char",ngram_range=(2,5),n_features=2**19,alternate_sign=False,
                             norm=None,lowercase=False,dtype=np.float32),
            HashingVectorizer(analyzer="word",token_pattern=r"(?u)\b\w+\b",ngram_range=(1,2),
                             n_features=2**18,alternate_sign=False,norm=None,lowercase=False,dtype=np.float32)]
        for a,v in zip(self.raw,hv):
            if a.shape!=(len(strings),v.n_features) or (a[checks]!=v.transform([strings[i] for i in checks])).nnz:
                raise ValueError("Historical hash cache does not match this caption corpus")

    def profiles(self,fit,q_idx,q_language):
        c=self.c
        out={k:np.zeros((len(q_idx),8),np.float32) for k in CANDIDATES}
        for lan in range(len(c.language)):
            tr=fit[c.li[fit]==lan]
            test=np.flatnonzero(q_language==lan)
            if len(tr)<max(KVALUES) or not len(test):
                continue
            # Unchanged exact text strings produce unchanged retrieval, even
            # when the competition decoy references a different painting.
            uq,inverse=np.unique(q_idx[test],return_inverse=True)
            # Sort by row order to make tie-breaking deterministic.
            tr=np.sort(tr); labels=c.y[tr]; arr=np.eye(8,dtype=np.float32)[labels]
            pr=(arr.sum(0)+5)/(len(arr)+40)
            tx=[];qx=[]
            for raw in self.raw:
                tf=TfidfTransformer(sublinear_tf=True).fit(raw[self.ti[tr]])
                tx.append(tf.transform(raw[self.ti[tr]]).T.tocsr())
                qx.append(tf.transform(raw[uq]))
            z={k:np.empty((len(uq),8),np.float32) for k in CANDIDATES}
            for start in range(0,len(uq),96):
                s=slice(start,min(start+96,len(uq)))
                wc=(qx[1][s]@tx[1]).toarray()
                cc=(qx[0][s]@tx[0]).toarray()
                for view, mat in (("hybrid",.58*cc+.42*wc),("word",wc)):
                    kmax=max(KVALUES)
                    idx=np.argpartition(mat,-kmax,axis=1)[:,-kmax:]
                    v=np.take_along_axis(mat,idx,axis=1)
                    order=np.argsort(-v,axis=1,kind="stable")
                    idx=np.take_along_axis(idx,order,axis=1)
                    v=np.take_along_axis(v,order,axis=1)
                    hits=np.cumsum(np.square(np.maximum(v-.06,0))[:,:,None]*arr[idx],axis=1)
                    for k in KVALUES:
                        counts=hits[:,k-1]
                        post=(counts+.31*pr)/(counts.sum(1,keepdims=True)+.31)
                        z[(view,k)][s]=np.log(post)-np.log(pr)
            for which in CANDIDATES:
                out[which][test]=z[which][inverse]
        return out


def frozen_visual(c,bank,raw,t,td):
    """Exact trained CLS+patch residual from the current published .56560."""
    rid,decoy_rid=bank.oof("nb")
    to=np.empty_like(t);do=np.empty_like(t)
    for k,(h,f) in enumerate(zip(c.holdouts,c.fits)):
        v=bank.train_ids[h]; u=np.unique(v[v>=0]);j=np.searchsorted(u,v)
        q=np.random.default_rng(330+k).integers(len(u)-1,size=len(j))
        dec=u[q+(q>=j)]
        rs=train_model(c,raw,bank.train_ids,f,t,np.r_[v,dec],np.tile(t[h],(2,1)),"visual",644+k,(9,))[9]
        to[h],do[h]=np.split(rs,2)
    f=np.arange(len(c.train));n=len(c.dev);q=select_pair_ids(c,bank)
    devvision=train_model(c,raw,bank.train_ids,f,t,q,np.r_[td[:n],td],"visual",648,(9,))[9]
    ridge=bank.development(f)
    return .36*rid+.18*to,.36*decoy_rid+.18*do,.36*ridge+.18*devvision


def boosts(t,gate):
    if gate=="flat":return np.ones((len(t),1),np.float32)
    p=np.partition(t,-2,axis=1)
    return np.clip(1.40/(.90+p[:,-1]-p[:,-2]),.35,1.65)[:,None].astype(np.float32)


def run(root,source,dino,out,previous,cache):
    torch.set_num_threads(2)
    c=Corpus(root); nb=NeighborText(c,cache)
    bank=VisualBank(dino,c)
    with np.load(dino,allow_pickle=False) as z:
        if "patch_mean" not in z:
            raise ValueError("The .56560 reference requires the optional patch-mean DINO bank.")
        raw=np.column_stack((normalize(z["features"]),normalize(z["patch_mean"])))
    t,td=anchor(c,source)
    iv,idc,dev_iv=frozen_visual(c,bank,raw,t,td)
    ro=t+iv; do=t+idc
    oo={k:np.empty_like(t) for k in CANDIDATES}
    for kk,(h,f) in enumerate(zip(c.holdouts,c.fits)):
        res=nb.profiles(f,nb.ti[h],c.li[h])
        for k in res:oo[k][h]=res[k]
        print("Train lexical-neighbor fold",kk,flush=True)
    cand=[]
    for v,k in CANDIDATES:
        x=oo[(v,k)]
        for gate in ("flat","uncertain"):
            z=x*boosts(t,gate)
            for w in (.025,.045,.070,.10,.14,.20,.30):
                rt=(ro+w*z).argmax(1); dt=(do+w*z).argmax(1)
                s, folds=c.cv(rt); d,_=c.cv(dt)
                p=decoy_eval(c,rt,dt)
                st,_=c.cv((t+w*z).argmax(1))
                if s>d and p<.01:cand.append((s,st,v,k,gate,w,folds,d,p))
    if not cand:
        raise RuntimeError("No lexical-neighbor model passed the Train decoy guard.")
    fit,ts,v,k,gate,w,folds,dc,p=max(cand)
    selected=dict(train_cv=fit,train_text_cv=ts,view=v,neighbors=k,gate=gate,blend=w,
                  fold_f1=folds,train_decoy_cv=dc,decoy_p_train=p)
    print("Train-only lexical configuration fixed",json.dumps(selected),flush=True)
    ref,rr=save_variant(root,c,out,"anchor_check",td,dev_iv,previous)
    fi=np.arange(len(c.train)); langs=np.r_[c.ld,c.lp]
    em=nb.profiles(fi,np.r_[nb.di,nb.pi],langs)[(v,k)]
    actual=td+w*em*boosts(td,gate)
    m,ml=save_variant(root,c,out,"lexical_neighbors",actual,dev_iv)
    bcv,bf=c.cv(ro.argmax(1))
    ans={"anchor":ref,"neighbor_variant":m,"train_only_selection":selected,
         "anchor_cv":bcv,"anchor_cv_folds":bf,
         "paired_painting_ci95":bootstrap(c,ml,rr),
         "exact_previous_member_replay_verified":previous is not None}
    (out/"metrics.json").write_text(json.dumps(ans,indent=2)+"\n")
    print(json.dumps(ans,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("root","prior-artifacts","dino","out","anchor-zip","historical-hash-cache"):
        p.add_argument("--"+x,type=Path,required=x not in ("anchor-zip","historical-hash-cache"))
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    run(a.root,a.prior_artifacts,a.dino,a.out,a.anchor_zip,a.historical_hash_cache)
