"""Train-fold spatial DINO region decomposition for ST3."""
from pathlib import Path
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.utils.extmath import randomized_svd
from sklearn.metrics.pairwise import euclidean_distances
from scipy.linalg import eigh
from research.metrics import st3_scores
from research.submission import write_submission, validate_zip
from research.st3.experiments.dec16.common import load_experiment, covariance, contrast, fit, fit2

def base_setup(e,T):
    X=e.F["multi"]
    q,theta=fit2(X[T],X,e.K[T],e.N[T])
    cor=covariance(e.K[T],e.N[T],q[T])
    prec=np.linalg.inv(.35*np.eye(len(e.la))+.65*cor)
    qc,t=fit2(X[T],X,e.K[T],e.N[T],prec=prec,start=theta)
    sig=fit(e.F["sig"][T],e.F["sig"],e.K[T],e.N[T],.3,1.,1.,0.,0.)
    return X,qc,t,prec,sig

def project(X,T,d):
    mu=X[T].mean(0)
    XX=X-mu
    _,_,V=randomized_svd(XX[T],n_components=d,n_iter=4,random_state=125)
    return XX@V.T

def kernel_features(X,T,width,scale):
    m=X[T].mean(0)
    Y=X-m
    Y=Y/np.maximum(np.linalg.norm(Y,axis=1,keepdims=True),1e-12)
    D=euclidean_distances(Y,Y[T],squared=True)
    L=np.exp(-D*width)
    # Center only with respect to the fit paintings, not the prediction paintings.
    tm=L[T].mean(0,keepdims=True)
    L=L-tm-L.mean(1,keepdims=True)+tm.mean()
    block=(L[T]+L[T].T)*.5
    k=min(160,len(block)-1)
    val,v=eigh(block,subset_by_index=(len(block)-k,len(block)-1),check_finite=True)
    Z=L@v/np.sqrt(np.maximum(val,1e-8))
    Z*=scale/np.sqrt(max(np.mean(np.sum(Z[T]**2,axis=1)),1e-12))
    return Z

def kfit(X,T,e,prec,width,scale):
    W=np.column_stack([X,kernel_features(X,T,width,scale)])
    return fit2(W[T],W,e.K[T],e.N[T],prec=prec)[0]

def hfit(X,T,e,q,depth):
    z=project(X,T,64)
    P,L=q.shape
    pp,ll=np.indices((P,L))
    # Interpretable context, all from model forecasts, not other-language ground truth.
    qq=q.clip(.001,.999)
    feats=np.column_stack([z[pp.ravel()],ll.ravel(),qq.ravel(),np.repeat(qq.mean(1),L),
                           (qq-qq.mean(1,keepdims=True)).ravel()])
    fitmask=((e.N>0)&T[:,None]).ravel()
    n=e.N.ravel()[fitmask]
    # Positivity frequency residuals are weighted by their vote counts.
    target=(e.K/np.maximum(e.N,1)-q).ravel()[fitmask]
    h=HistGradientBoostingRegressor(loss="squared_error",max_iter=150,learning_rate=.045,
        max_leaf_nodes=2**depth,l2_regularization=4.,max_bins=96,min_samples_leaf=50,
        categorical_features=[64],early_stopping=False,random_state=42)
    h.fit(feats[fitmask],target,sample_weight=n*np.where(n>=5,1,.7))
    return np.clip(q+h.predict(feats).reshape(P,L),1e-6,1-1e-6)

def spatial_features(R,T,mode,scale):
    R=R/np.maximum(np.linalg.norm(R,axis=2,keepdims=True),1e-12)
    glob=R.mean(1)
    residual=R-glob[:,None,:]
    train=residual[T].reshape(-1,R.shape[-1])
    _,_,rot=randomized_svd(train,n_components=48,n_iter=3,random_state=127)
    z=residual@rot.T
    rows=z.reshape(len(R),3,3,-1)
    geom=[z[:,4],rows[:,:1].mean((1,2))-rows[:,2:].mean((1,2)),
          rows[:,:,:1].mean((1,2))-rows[:,:,2:].mean((1,2)),
          np.sqrt(np.mean(z*z,axis=1))]
    if mode=='global':
        Y=glob
    elif mode=='spatial':
        Y=np.column_stack(geom)
    else:
        Y=np.column_stack([glob,*geom])
    Y=np.clip((Y-Y[T].mean(0))/np.maximum(Y[T].std(0),1e-6),-4,4)
    return Y*(scale/np.sqrt(Y.shape[1]))

def spatial_inputs(e):
    z=np.load(e.root/'dinov2_st2_spatial_features.npz',allow_pickle=False)
    pi=pd.Index(z['paintings']).get_indexer(e.pa)
    assert np.all(pi[e.valid]>=0) and np.all(pi[e.devv]>=0)
    R=z['patch_mean'][np.maximum(pi,0)].astype(float)
    R[pi<0]=0
    assert R.shape[1:]==(9,384)
    return R

def run():
    e=load_experiment()
    R=spatial_inputs(e)
    variants={'patch_mean':("global",.28),'region_light':("spatial",.18),
              'region_medium':("spatial",.32),'mean_and_region':("both",.25)}
    names=list(variants)
    def pred(X,T,pr,q,key):
        W=np.column_stack([X,spatial_features(R,T,*variants[key])])
        return fit2(W[T],W,e.K[T],e.N[T],prec=pr)[0]
    out={k:np.zeros_like(e.K) for k in ["ref",*names]}
    for f in range(4):
        t=e.valid&(e.fold!=f);v=e.valid&(e.fold==f)
        X,q,t0,pr,s=base_setup(e,t)
        out["ref"][v]=.25*s[v]+.75*q[v]
        for k in names:
            z=pred(X,t,pr,q,k)
            out[k][v]=out["ref"][v]+.75*(z[v]-q[v])
        print(f,"scores",{k:float(contrast(z[v].clip(1e-6,1-1e-6),e.pt[v],e.N[v]>=5).mean()) for k,z in out.items()},flush=True)
    ref=out["ref"]
    old=float(contrast(ref[e.valid],e.pt[e.valid],e.N[e.valid]>=5).mean())
    cand=[]
    for k in names:
        for w in (.20,.4,.65,1):
            z=(1-w)*ref+w*out[k]
            score=float(contrast(z[e.valid].clip(1e-6,1-1e-6),e.pt[e.valid],e.N[e.valid]>=5).mean())
            cand.append((score,k,w))
    new,key,w=max(cand);z=(1-w)*ref+w*out[key]
    fd=[float(contrast(z[v].clip(1e-6,1-1e-6),e.pt[v],e.N[v]>=5).mean()-contrast(ref[v],e.pt[v],e.N[v]>=5).mean()) for v in [e.valid&(e.fold==f) for f in range(4)]]
    r=dict(selection=key,weight=w,train_ref=old,train_new=new,fold_deltas=fd,train_top=sorted(cand,reverse=True)[:6])
    if new<=old:
        r['status']='no Train improvement; Development not opened'
    else:
        X,q,t0,pr,s=base_setup(e,e.valid)
        z=pred(X,e.valid,pr,q,key)
        q1=np.where(e.devv[e.pde],np.clip(e.anchor+.75*w*(z[e.pde,e.lde]-q[e.pde,e.lde]),1e-6,1-1e-6),e.anchor)
        a=st3_scores(e.g.assign(p_positive=e.anchor));b=st3_scores(e.g.assign(p_positive=q1))
        delta=(b['by_painting']-a['by_painting']).to_numpy()
        ci=np.quantile(np.random.default_rng(279).choice(delta,(30000,len(delta)),replace=True).mean(1),[.025,.975])
        r.update(dev_rows=len(e.g),eligible=len(delta),baseline=float(a['contrast']),candidate=float(b['contrast']),
              baseline_loss=float(a['log_loss']),candidate_loss=float(b['log_loss']),ci95=ci.tolist())
        if b['contrast']>a['contrast']:
            path=e.out/'ST3_Development_Contraste_Spatial.zip'
            write_submission(path,'st3',e.dv,{'predictions.csv':e.g[e.keys].assign(p_positive=q1)})
            validate_zip(path,'st3',e.dv)
            with ZipFile(path) as arc:
                chk=pd.read_csv(arc.open('predictions.csv')).merge(e.g[e.keys+['k','n']],on=e.keys,validate='one_to_one')
            assert np.isclose(st3_scores(chk)['contrast'],b['contrast'],rtol=0,atol=1e-12)
            r['archive']=path.name
    (e.out/'spatial_metrics.json').write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2),flush=True)

if __name__=="__main__":
    run()
