"""Stage-wise Newton calibration of the archived ST2 incumbent."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.tree import DecisionTreeRegressor
from sklearn.decomposition import PCA
from dot_cv import K,S,T,prepare,votes,design,load_phase,st2_scores,validate_zip,write_submission
from refine import adjust

# Predeclared, deliberately small trees and shrinkage.
N_TREES=24
ETA=.08
L2=120.

def bank_load(path):
    with np.load(path,allow_pickle=False) as a:
        return pd.Index(a['paintings']),a['x'].astype(float),a['semantic'].astype(float)

def cal_features(x):
    return adjust(x.scale.to_numpy(),.5,1,.5)+.2*np.tanh(x.surprise.to_numpy())*x.prior.to_numpy()

def group_rows(d):
    d=d.copy()
    if 'w' in d:
        d['w']=d.groupby(T).w.transform('sum')
    return d.drop_duplicates(T).reset_index(drop=True)

def transform(fit,bank):
    ix, raw, sem=bank
    ids=ix.get_indexer(fit.painting.unique())
    assert (ids>=0).all()
    pca=PCA(n_components=24,whiten=True,random_state=23,svd_solver='randomized')
    pca.fit(raw[ids])
    langs=pd.Index(sorted(fit.target_language.unique()))
    def make(d,x):
        d=d.copy()
        x=x.reset_index(drop=True)
        assert len(d)==len(x)
        f=pd.concat([d.reset_index(drop=True),x.add_prefix('f2_')],axis=1)
        f=group_rows(f)
        x=f.filter(regex='^f2_').rename(columns=lambda k:k[3:])
        src=d.drop_duplicates(S+['source_language'])
        panel=src.pivot(index=S,columns='source_language',values='source_p_positive').reindex(columns=langs)
        P=panel.reindex(pd.MultiIndex.from_frame(f[S])).to_numpy()
        seen=np.isfinite(P)
        assert seen.any(1).all()
        lo=np.nanmin(P,axis=1)
        hi=np.nanmax(P,axis=1)
        L=langs.get_indexer(f.target_language)
        assert (L>=0).all()
        z=cal_features(x)
        X=np.column_stack([x.to_numpy(),np.nan_to_num(P,nan=-1),seen,lo,hi,np.nanmean(P,axis=1),np.eye(len(langs))[L]])
        ids=ix.get_indexer(f.painting)
        assert (ids>=0).all()
        V=np.column_stack([pca.transform(raw[ids]).clip(-5,5),sem[ids]])
        return f,z,X,np.column_stack([X,V])
    return make

def boost(F,z,Y,w,Q,offset):
    z=z.copy(); offset=offset.copy()
    w=w/w.sum()*len(w)
    for step in range(N_TREES):
        p=expit(z)
        h=(p*(1-p)).clip(.025,None)
        r=Y-p
        model=DecisionTreeRegressor(max_leaf_nodes=6,max_depth=3,min_samples_leaf=160,random_state=340+step)
        model.fit(F,r/h,sample_weight=w*h)
        leaf=model.apply(F)
        u=np.bincount(leaf,weights=w*r,minlength=model.tree_.node_count)
        den=np.bincount(leaf,weights=w*h,minlength=model.tree_.node_count)+L2
        update=(u/den).clip(-.6,.6)
        z+=ETA*update[leaf]
        offset+=ETA*update[model.apply(Q)]
    return expit(offset).clip(.01,.99)

def loss(rows,p):
    y=(rows.k/rows.n).to_numpy()
    return float(rows.w.to_numpy()@(-y*np.log2(p)-(1-y)*np.log2(1-p)))

def fit_predict(train,query,xtrain,xquery,bank):
    assert set(train.painting).isdisjoint(query.painting)
    make=transform(train,bank)
    tr,z,F,V=make(train,xtrain)
    te,a,Q,U=make(query,xquery)
    y=(tr.k/tr.n).to_numpy()
    p=boost(F,z,y,tr.w.to_numpy(),Q,a)
    q=boost(V,z,y,tr.w.to_numpy(),U,a)
    return te,expit(a).clip(.01,.99),p,q

def main(args):
    bank=bank_load(args.bank)
    d=prepare()
    x=d.filter(regex='^f_').rename(columns=lambda k:k[2:])
    stats=[]
    for fold in sorted(d.fold.unique()):
        te=d.fold.eq(fold)
        rows,ref,p,q=fit_predict(d.loc[~te],d.loc[te],x.loc[~te],x.loc[te],bank)
        base=loss(rows,ref)
        stats.append({'fold':int(fold),'anchor':base,'panel':loss(rows,p),'multimodal':loss(rows,q),
                      'panel_delta':loss(rows,p)-base,'multimodal_delta':loss(rows,q)-base})
    np.testing.assert_allclose(np.mean([r['anchor'] for r in stats]),.6456085250591584,atol=1e-10,rtol=0)
    passed=all(r['multimodal_delta']<0 for r in stats)
    result={'folds':stats,'trees':N_TREES,'eta':ETA,'leaf_l2':L2,'passed':passed}
    if passed and args.development:
        phase=load_phase('.','st2')
        validate_zip('base69175.zip','st2',phase)
        query=phase.merge(pd.read_csv('base69175.zip'),on=K,validate='one_to_one').assign(mask=0)
        rows,ref,p,q=fit_predict(d,query,x,design(query,votes('train')),bank)
        gold=votes('val')[['painting','language','k','n']].rename(columns={'language':'target_language'})
        for name,values in [('reference',ref),('candidate',q)]:
            pred=query[K+['mask']].merge(rows[T].assign(p_positive=values),on=T,validate='many_to_one').drop(columns='mask')
            assert len(pred)==2320
            scored=phase.merge(pred,on=K,validate='one_to_one').merge(gold,validate='many_to_one')
            result[name]={k:float(v) for k,v in st2_scores(scored).items() if np.isscalar(v)}
            if name=='candidate':
                write_submission('ST2_Residual_Boost.zip','st2',phase,{'predictions.csv':pred})
                validate_zip('ST2_Residual_Boost.zip','st2',phase)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',required=True)
    p.add_argument('--development',action='store_true')
    main(p.parse_args())
