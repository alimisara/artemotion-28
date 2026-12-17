from panel_cv import *
def additional(frame):
    k,n=aux(frame)
    chunks=pd.read_csv('annotations/artelingo28_train_val.csv',usecols=['split','painting','language','emotion'],chunksize=10000)
    g=sentiment_groups(pd.concat([c[c.split=='train'] for c in chunks]),1)
    def mat(col):
        return g.pivot(index='painting',columns='language',values=col).reindex(index=frame.index,columns=frame.columns).fillna(0).values
    return mat('k'),mat('n')
def aug(y,x,obs,xq,vis,seed,kn,mode,epochs=40):
    rng=np.random.default_rng(seed)
    prior=(np.nansum(y,0)+4*.67)/(np.isfinite(y).sum(0)+4)
    prior=prior.astype('f')
    iq=inputs(obs,np.isfinite(obs),prior)
    if vis:
        mean=x.mean(0)
        x=(x-mean)*2
        iq=np.hstack([iq,(xq-mean)*2])
    h=64
    w=rng.normal(0,.13,(iq.shape[1],h)).astype('f')
    b=rng.normal(0,.07,(h,y.shape[1])).astype('f')
    bias=logit(prior)
    params=[w,b,bias]
    mom=[np.zeros_like(t) for t in params]
    var=[np.zeros_like(t) for t in params]
    valid=np.isfinite(y)
    target=np.nan_to_num(y)
    k,n=kn
    target=(k/np.maximum(n,1)).astype('f')
    importance=np.where(valid,1,mode*n/5).astype('f')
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
            err=(expit(z@b+bias)-target[idx])*(importance[idx]*~m[idx])/len(idx)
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
def run_aug(y,x,obs,xq,kn):
    models={}
    for mode in [.35,1,2]:
        runs=[aug(y,x,obs,xq,True,s,kn,mode) for s in (17,73,149,263)]
        for ep in runs[0]:
            models[f'aug_{mode}_{ep}']=np.mean([r[ep] for r in runs],0)
    return models
def run_multi():
    frame,y,x=train()
    k,n=additional(frame)
    data=np.load('cv_run/oof.npz')
    masks,fold=data['masks'],data['fold']
    obs=np.where(masks,y,np.nan)
    oof={}
    for f in range(5):
        tr,te=fold!=f,fold==f
        z=obs[:,te].reshape(-1,y.shape[1])
        for name,p in run_aug(y[tr],x[tr],z,np.tile(x[te],(len(masks),1)),(k[tr],n[tr])).items():
            oof.setdefault(name,np.zeros_like(obs))[:,te]=p.reshape(obs[:,te].shape)
    np.savez_compressed(dest/'multi.npz',**oof)
    print(report(oof).head())
if __name__=='__main__' and sys.argv[1]=='cv': run_multi()
