"""Run from repository root with Python, NumPy, pandas, scipy and sklearn."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from research.data import sentiment_groups,load_phase,KEYS
from research.submission import write_submission,validate_zip
from research.metrics import st2_scores
out=Path('cv_run')
out.mkdir(exist_ok=True)
cache=Path('results/st2-visual-ablation/openclip_embeddings.npz')
def groups(split):
    chunks=pd.read_csv('annotations/artelingo28_train_val.csv',usecols=['split','painting','language','emotion'],chunksize=10000)
    return sentiment_groups(pd.concat([c.loc[c.split.eq(split)] for c in chunks]))
def visual(names):
    with np.load(cache) as f:
        return pd.DataFrame(f['x'],index=f['paintings']).loc[names].to_numpy(dtype='f')
def mask(y,rng):
    ok=np.isfinite(y)
    ranks=np.argsort(np.argsort(rng.random(y.shape)+2*(~ok)),axis=1)
    return ranks<(ok.sum(1)//2)[:,None]
def inputs(y,m,prior):
    delta=np.where(m,y-prior,0)
    n=m.sum(1,keepdims=True)
    avg=delta.sum(1,keepdims=True)/(n+.5)
    raw=np.where(m,y,0).sum(1,keepdims=True)
    return np.hstack([delta*2,m*.18,avg*5,logit((raw+.5)/(n+1)),n*.07,np.ones_like(n)]).astype('f')
def fit(y,x,obs,xq,vis,seed,epochs=60):
    rng=np.random.default_rng(seed)
    prior=(np.nansum(y,0)+4*.67)/(np.isfinite(y).sum(0)+4)
    prior=prior.astype('f')
    iq=inputs(obs,np.isfinite(obs),prior)
    if vis:
        mean=x.mean(0)
        x=(x-mean)*2
        iq=np.hstack([iq,(xq-mean)*2])
    h=48
    w=rng.normal(0,.13,(iq.shape[1],h)).astype('f')
    b=rng.normal(0,.07,(h,y.shape[1])).astype('f')
    bias=logit(prior)
    params=[w,b,bias]
    mom=[np.zeros_like(t) for t in params]
    var=[np.zeros_like(t) for t in params]
    valid=np.isfinite(y)
    target=np.nan_to_num(y)
    preds={}
    step=0
    for epoch in range(1,epochs+1):
        m=mask(y,rng)
        a=inputs(y,m,prior)
        if vis:
            a=np.hstack([a,x*(rng.random(x.shape)>.25).astype('f')/.75])
        order=rng.permutation(len(y))
        for j in range(0,len(y),128):
            idx=order[j:j+128]
            z=np.tanh(a[idx]@w)
            err=(expit(z@b+bias)-target[idx])*(valid[idx]&~m[idx])/len(idx)
            grad=[a[idx].T@((err@b.T)*(1-z*z)),z.T@err,err.sum(0)]
            step+=1
            rate=.005*np.sqrt(1-.999**step)/(1-.9**step)
            for i,(t,d) in enumerate(zip(params,grad)):
                mom[i]=.9*mom[i]+.1*d
                var[i]=.999*var[i]+.001*d*d
                t-=rate*mom[i]/(np.sqrt(var[i])+1e-7)
        if epoch in (5,8,10,12,15,20,25,40,60):
            preds[epoch]=expit(np.tanh(iq@w)@b+bias)
    return preds
def models(y,x,obs,xq):
    pred={}
    for vis in (False,True):
        runs=[fit(y,x,obs,xq,vis,s) for s in [17,73,149,263]]
        for ep in runs[0]:
            pred[f'{int(vis)}_{ep}']=np.mean([r[ep] for r in runs],0)
    return pred
def weights(m,hidden):
    # Each observed source-target pair receives equal weight within target.
    counts=m.astype(float).T@hidden
    inv=(counts>0)/np.maximum(counts,1)/np.maximum((counts>0).sum(0),1)
    wt=(m@inv)*hidden
    return wt/wt.sum()
def loss(y,p,wt):
    p=np.clip(p.astype(float),.01,.99)
    return float(-np.sum(wt*(y*np.log2(p)+(1-y)*np.log2(1-p))))
def train():
    frame=groups('train').pivot(index='painting',columns='language',values='p_positive')
    frame=frame.loc[frame.count(axis=1)>=2]
    return frame,frame.to_numpy(dtype='f'),visual(frame.index)
def cv():
    frame,y,x=train()
    fold=np.random.default_rng(8321).permutation(len(y))%5
    pd.Series(fold,index=frame.index,name='fold').to_csv(out/'folds.csv')
    masks=np.stack([mask(y,np.random.default_rng(300+i)) for i in range(6)])
    obs=np.where(masks,y,np.nan)
    oof={}
    for f in range(5):
        test=fold==f
        assert not set(frame.index[test])&set(frame.index[~test])
        z=obs[:,test].reshape(-1,y.shape[1])
        r=models(y[~test],x[~test],z,np.tile(x[test],(len(masks),1)))
        for k,p in r.items():
            oof.setdefault(k,np.zeros_like(obs))[:,test]=p.reshape(obs[:,test].shape)
        print('fold',f,len(y[test]),flush=True)
    np.savez_compressed(out/'oof.npz',**oof,masks=masks,y=y,fold=fold)
def transform(p,family,scale,offset):
    z=logit(np.clip(p.astype(float),1e-6,1-1e-6))
    if family=='center':
        z=z*(1-scale*np.exp(-z*z))
    else:
        z=z*scale+offset
    return np.clip(expit(z),.01,.99)
def select():
    data=np.load(out/'oof.npz')
    masks,y,fold=[data[k] for k in ['masks','y','fold']]
    wt=np.array([weights(m,np.isfinite(y)&~m) for m in masks])/len(masks)
    assert not np.any(wt[masks])
    truth=np.nan_to_num(y)
    candidates=[]
    for ep in [5,8,10,12,15,20,25,40,60]:
        for blend in [0,.25,.5,.75,1]:
            p=(1-blend)*data[f'0_{ep}']+blend*data[f'1_{ep}']
            candidates.append((loss(truth,p,wt),ep,blend))
    pd.DataFrame(candidates,columns=['loss','epoch','visual_weight']).sort_values('loss').to_csv(out/'models.csv',index=False)
    _,ep,b=min(candidates)
    p=(1-b)*data[f'0_{ep}']+b*data[f'1_{ep}']
    trials=[('identity',1,0)]+[('temperature',s,0) for s in [.8,.9,.95,1.05,1.1,1.2]]
    trials += [('affine',s,o) for s in [.9,.95,1,1.05,1.1] for o in [-.1,-.05,.05,.1]]
    trials += [('center',s,0) for s in [.1,.25,.5,.75,1]]
    scores=[]
    for family,s,o in trials:
        q=transform(p,family,s,o)
        scores.append((loss(truth,q,wt),family,s,o))
    pd.DataFrame(scores,columns=['loss','family','scale','offset']).sort_values('loss').to_csv(out/'calibration.csv',index=False)
    val,family,s,o=min(scores)
    spec=dict(epoch=ep,visual_weight=b,family=family,scale=s,offset=o,cv_loss=val)
    print(spec)
    (out/'grid.json').write_text(json.dumps(spec,indent=2))
if __name__=='__main__' and sys.argv[1]=='cv':
    cv()
    select()
def calibrators(pred,y,wt):
    from sklearn.isotonic import IsotonicRegression
    from scipy.optimize import minimize
    use=wt>0
    p=pred[use].astype(float)
    t=np.broadcast_to(y,pred.shape)[use]
    w=wt[use]
    z=logit(p)
    result={'identity':{}}
    for name,bounds in [('temperature',[(.1,3),(0,0)]),('platt',[(.1,3),(-2,2)])]:
        def objective(par):
            a=par[0]*z+par[1]
            return np.sum(w*(np.logaddexp(0,a)-t*a))
        opt=minimize(objective,[1,0],bounds=bounds,tol=1e-10)
        assert opt.success
        result[name]=dict(scale=opt.x[0],offset=opt.x[1])
    iso=IsotonicRegression(out_of_bounds='clip').fit(p,t,sample_weight=w)
    result['isotonic']=dict(x=iso.X_thresholds_.tolist(),y=iso.y_thresholds_.tolist())
    for strength in [.25,.5,.75,1.]:
        result[f'center_{strength}']=dict(scale=strength,offset=0)
    return result
def apply(p,name,par):
    if name=='identity': return p
    if name=='isotonic': return np.clip(np.interp(p,par['x'],par['y']),.01,.99)
    return transform(p,name.split('_')[0],**par)
def ensemble(y,x,obs,xq,ep,b):
    res=0
    for vis,weight in [(True,b),(False,1-b)]:
        if weight:
            res+=weight*np.mean([fit(y,x,obs,xq,vis,s,ep)[ep] for s in [17,73,149,263]],0)
    return res
def calibration_cv():
    frame,y,x=train()
    data=np.load(out/'oof.npz')
    fold,masks=data['fold'],data['masks']
    spec=json.loads((out/'grid.json').read_text())
    ep,b=spec['epoch'],spec['visual_weight']
    p=(1-b)*data[f'0_{ep}']+b*data[f'1_{ep}']
    wt=np.array([weights(m,np.isfinite(y)&~m) for m in masks])/len(masks)
    results={}
    for f in range(5):
        # Build inner OOF scores without any observations from outer fold f.
        inner=np.zeros_like(p)
        for j in range(5):
            if j==f: continue
            tr=(fold!=f)&(fold!=j)
            q=fold==j
            obs=np.where(masks[:,q],y[q],np.nan).reshape(-1,y.shape[1])
            inner[:,q]=ensemble(y[tr],x[tr],obs,np.tile(x[q],(len(masks),1)),ep,b).reshape(inner[:,q].shape)
        tr=fold!=f
        iw=np.array([weights(m,np.isfinite(y[tr])&~m) for m in masks[:,tr]])/len(masks)
        for name,par in calibrators(inner[:,tr],y[tr],iw).items():
            results.setdefault(name,np.zeros_like(p,dtype=float))[:,~tr]=apply(p[:,~tr],name,par)
    rows=[]
    for name,q in results.items():
        rows.append([name,loss(np.nan_to_num(y),q,wt)]+[loss(np.nan_to_num(y),q,wt*(fold==f)[:,None])/wt[:,fold==f].sum() for f in range(5)])
    table=pd.DataFrame(rows,columns=['family','loss']+[f'fold_{i}' for i in range(5)]).sort_values('loss')
    table.to_csv(out/'calibration_cv.csv',index=False)
    print(table)
    name=table.iloc[0].family
    spec=dict(epoch=ep,visual_weight=b,family=name,parameters=calibrators(p,y,wt)[name],cv_loss=table.iloc[0].loss)
    (out/'frozen.json').write_text(json.dumps(spec,indent=2))
if __name__=='__main__' and sys.argv[1]=='cv':
    calibration_cv()
def predict():
    spec=json.loads((out/'frozen.json').read_text())
    frame,y,x=train()
    d=load_phase('.','st2')
    src=d.drop_duplicates(['painting','source_language']).pivot(index='painting',columns='source_language',values='source_p_positive')
    obs=src.reindex(columns=frame.columns).to_numpy(dtype='f')
    i=src.index.get_indexer(d.painting)
    j=frame.columns.get_indexer(d.target_language)
    assert min(i)>=0 and min(j)>=0 and np.isnan(obs[i,j]).all()
    assert not set(frame.index)&set(src.index)
    p=ensemble(y,x,obs,visual(src.index),spec['epoch'],spec['visual_weight'])
    pred=apply(p,spec['family'],spec['parameters'])
    rows=d[KEYS['st2']].assign(p_positive=pred[i,j])
    path=out/'ST2_CV_Development.zip'
    write_submission(path,'st2',d,{'predictions.csv':rows})
    validate_zip(path,'st2',d)
    print(len(rows),hashlib.sha256(path.read_bytes()).hexdigest())
def evaluate():
    p=pd.read_csv(out/'ST2_CV_Development.zip')
    gold=groups('val').rename(columns={'language':'target_language'}).drop(columns='p_positive')
    v=load_phase('.','st2').merge(p,validate='one_to_one').merge(gold,validate='many_to_one')
    assert len(v)==len(p)
    stats=st2_scores(v,evaluation=False)
    stats.pop('by_target').to_csv(out/'dev_languages.csv')
    stats.update(rows=len(v),languages=v.target_language.nunique(),paintings=v.painting.nunique())
    print(stats)
    (out/'dev.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='predict': predict()
    if sys.argv[1]=='evaluate': evaluate()
