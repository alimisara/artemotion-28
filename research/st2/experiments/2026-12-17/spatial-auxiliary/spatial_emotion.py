"""Eight-emotion spatial auxiliary head for ST2; selection uses only Train folds."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit,softmax
from sklearn.decomposition import PCA
from dot_cv import K,S,T,design,load_phase,prepare,st2_scores,validate_zip,votes,write_submission
from refine import adjust

LABELS=['amusement','awe','contentment','excitement','anger','disgust','fear','sadness']
WEIGHTS=np.array([0.,.025,.05,.10,.20])
EPS=.01

def anchor(x):
    return adjust(x.scale.to_numpy(),.5,1,.5)+.2*np.tanh(x.surprise.to_numpy())*x.prior.to_numpy()

def train_counts(path):
    a=pd.read_csv(path,usecols=['split','painting','language','emotion'])
    a=a[a.split.eq('train')&a.emotion.isin(LABELS)]
    return a.groupby(['painting','language']).emotion.value_counts().unstack(fill_value=0).reindex(columns=LABELS,fill_value=0).reset_index()

def load_spatial(path):
    with np.load(path,allow_pickle=False) as z:
        p=pd.Index(z['paintings'])
        r=z['patch_mean'].astype(float)
    assert p.is_unique and r.shape[1:]==(9,384) and np.isfinite(r).all()
    r=r/np.maximum(np.linalg.norm(r,axis=2,keepdims=True),1e-12)
    q=r.reshape(len(r),3,3,-1)
    return p,np.column_stack([r.mean(1),r[:,4]-r.mean(1),
                               q[:,0].mean(1)-q[:,2].mean(1),
                               q[:,:,0].mean(1)-q[:,:,2].mean(1)])

def auxiliary(query, train, bank):
    index,X=bank
    fit=train[train.painting.isin(index)].copy()
    assert set(fit.painting).isdisjoint(query.painting)
    a=index.get_indexer(fit.painting)
    pca=PCA(n_components=64,whiten=True,random_state=1702,svd_solver='randomized')
    pca.fit(X[np.unique(a)])
    U=pca.transform(X).clip(-6,6)
    G=U[a]
    C=fit[LABELS].to_numpy(float)
    n=C.sum(1)
    w=np.sqrt(n)
    overall=(C.sum(0)+1)/(n.sum()+len(LABELS))
    sums=fit.groupby('language')[LABELS].sum()
    pri=(sums+12*overall).div(sums.sum(axis=1)+12,axis=0)
    Q=pri.loc[fit.language].to_numpy()
    y=np.log((C+4*Q)/(n[:,None]+4))-np.log(Q)
    D=G.T@(w[:,None]*G)+70*np.eye(G.shape[1])
    beta=np.linalg.solve(D,G.T@(w[:,None]*y))
    all_val=query[[*S,'source_language','source_p_positive']].drop_duplicates()
    qp=query[T].drop_duplicates()
    out=[]
    for rows,col in [(all_val,'source_language'),(qp,'target_language')]:
        pos=index.get_indexer(rows.painting)
        V=U[np.maximum(0,pos)]
        L=rows[col].to_numpy()
        ans=np.empty(len(rows))
        for lang in np.unique(L):
            j=L==lang; tr=fit.language.eq(lang).to_numpy()
            B=G[tr]; ww=w[tr]
            reg=200*np.eye(G.shape[1])
            loc=np.linalg.solve(B.T@(ww[:,None]*B)+reg,B.T@(ww[:,None]*(y[tr]-B@beta)))
            prior=pri.loc[lang].to_numpy() if lang in pri.index else overall
            u=V[j]@(beta+loc)
            u[pos[j]<0]=0.
            ans[j]=softmax(np.log(prior)+u,axis=1)[:,:4].sum(1)
        out.append(ans)
    all_val=all_val.assign(residual=all_val.source_p_positive-out[0])
    ag=all_val.groupby(S).residual.mean().rename('panel_residual')
    qp=qp.assign(visual=out[1]).join(ag,on=S)
    qp['aux']=(qp.visual+.7*qp.panel_residual).clip(EPS,1-EPS)
    return query[T].merge(qp[T+['aux']],on=T,validate='many_to_one').aux.to_numpy()

def loss(d,p):
    y=(d.k/d.n).to_numpy()
    p=p.clip(EPS,1-EPS)
    return float((-d.w.to_numpy()*(y*np.log2(p)+(1-y)*np.log2(1-p))).sum())

def run(opt):
    train=train_counts(opt.annotations)
    bank=load_spatial(opt.features)
    d=prepare()
    scores=[]
    for f in range(3):
        rows=d[d.fold.eq(f)]
        fit=train[~train.painting.isin(rows.painting)]
        p=auxiliary(rows,fit,bank)
        ref=expit(anchor(rows.filter(regex='^f_').rename(columns=lambda k:k[2:]))).clip(EPS,1-EPS)
        scores.append([loss(rows,(1-c)*ref+c*p) for c in WEIGHTS])
    scores=np.array(scores)
    np.testing.assert_allclose(scores[:,0].mean(),.6456085250591584,atol=1e-10,rtol=0.)
    delta=scores-scores[:,[0]]
    j=int(scores.mean(0).argmin())
    outer=[int(scores[np.arange(3)!=f].mean(0).argmin()) for f in range(3)]
    passed=j!=0 and (delta[:,j]<0).all() and all(delta[f,k]<=0 for f,k in enumerate(outer))
    stats=dict(weights=WEIGHTS.tolist(),fold_scores=scores.tolist(),fold_deltas=delta.tolist(),
               chosen_weight=float(WEIGHTS[j]),outer_choice=WEIGHTS[outer].tolist(),
               outer_deltas=[float(delta[f,k]) for f,k in enumerate(outer)],passed=bool(passed))
    if passed and opt.development:
        phase=load_phase('.','st2')
        validate_zip('base69175.zip','st2',phase)
        rows=phase.merge(pd.read_csv('base69175.zip'),on=K,validate='one_to_one').assign(mask=0)
        assert len(rows)==2320 and rows.painting.nunique()==83 and set(rows.painting).isdisjoint(train.painting)
        ref=expit(anchor(design(rows,votes('train')))).clip(EPS,1-EPS)
        p=auxiliary(rows,train,bank)
        sub=rows[K].assign(p_positive=((1-WEIGHTS[j])*ref+WEIGHTS[j]*p).clip(EPS,1-EPS))
        gold=votes('val')[['painting','language','k','n']].rename(columns={'language':'target_language'})
        for name,data in [('reference',rows[K].assign(p_positive=ref)),('candidate',sub)]:
            joined=phase.merge(data,on=K,validate='one_to_one').merge(gold,validate='many_to_one')
            assert len(joined)==2320
            res=st2_scores(joined)
            stats['development_'+name]={k:float(v) for k,v in res.items() if np.isscalar(v)}
        write_submission('ST2_Spatial_Emotion.zip','st2',phase,{'predictions.csv':sub})
        validate_zip('ST2_Spatial_Emotion.zip','st2',phase)
    print(json.dumps(stats,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--development',action='store_true')
    run(p.parse_args())

