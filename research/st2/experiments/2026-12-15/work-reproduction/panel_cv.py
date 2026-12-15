from cv_st2 import *
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
dest=Path('panel_run')
dest.mkdir(exist_ok=True)
def aux(frame):
    chunks=pd.read_csv('annotations/artelingo28_train_val.csv',usecols=['split','painting','language','emotion'],chunksize=10000)
    g=sentiment_groups(pd.concat([c[c.split=='train'] for c in chunks]),1)
    def mat(col):
        return g.pivot(index='painting',columns='language',values=col).reindex(index=frame.index).fillna(0).values
    return mat('k'),mat('n')
def kernels(names):
    a=np.load(cache)
    idx=pd.Index(a['paintings']).get_indexer(names)
    assert min(idx)>=0
    x=a['x'][idx].astype(float)
    s=a['semantic'][idx].astype(float)
    k=x@x.T
    dist=np.maximum(0,2-2*k)
    return [k, np.exp(-dist*1.4), s@s.T]
def features(ks,tr,te,kn):
    k,n=(a[tr] for a in kn)
    base=(k.sum(0)+1)/(n.sum(0)+2)
    r=k-n*base
    targets=np.column_stack([r.sum(1)/n.sum(1),r/5])
    def one(K):
        A=K[np.ix_(tr,tr)]
        B=K[np.ix_(te,tr)]
        mean=A.mean(0)
        scale=A.diagonal().mean()-mean.mean()
        return (A-mean-mean[:,None]+mean.mean())/scale,(B-mean-B.mean(1)[:,None]+mean.mean())/scale
    a,b,c=map(one,ks)
    ret=[]
    for weights,ridge in [((1,0,0),3),((.6,.3,.1),.6),((0,0,1),1)]:
        A,B=[sum(w*m for w,m in zip(weights,ms)) for ms in zip(a,b,c)]
        inv=cho_solve(cho_factor(A+ridge*np.eye(len(A))),np.eye(len(A)))
        coef=inv@targets
        ret.append((targets-coef/inv.diagonal()[:,None],B@coef))
    return [np.hstack([u[:,0:1] for u in v]+[v[1][:,1:]]) for v in zip(*ret)]
def net(y,x,obs,xq,seed,style):
    rng=np.random.default_rng(seed)
    prior=((np.nansum(y,0)+3*.65)/(np.isfinite(y).sum(0)+3)).astype('f')
    valid=np.isfinite(y)
    target=np.nan_to_num(y)
    def design(y,m,x):
        base=inputs(y,m,prior)
        d=np.where(m,y-prior,0)
        n=m.sum(1,keepdims=True)
        mu=d.sum(1,keepdims=True)/(n+.01)
        spread=np.sqrt(((d-m*mu)**2).sum(1,keepdims=True)/(n+.01))
        if style==0: return np.hstack([base,x[:,:3]*3]).astype('f')
        extra=[(d-m*mu)*1.2,spread,(m*(yclip(y)==1)).sum(1,keepdims=True)/(n+.1)]
        return np.hstack([base,*extra,x[:,:3]*3,x[:,3:]*(.5 if style==1 else 1.5)]).astype('f')
    def yclip(a):return np.nan_to_num(a)
    iq=design(obs,np.isfinite(obs),xq)
    h=48
    w=rng.normal(0,.12,(iq.shape[1],h)).astype('f')
    b=rng.normal(0,.06,(h,y.shape[1])).astype('f')
    bias=logit(prior)
    params=[w,b,bias]
    mom=[np.zeros_like(t) for t in params]
    var=[np.zeros_like(t) for t in params]
    preds={}
    step=0
    for epoch in range(1,41):
        m=mask(y,rng)
        a=design(y,m,x)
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
        if epoch in (5,10,20,40):
            preds[epoch]=expit(np.tanh(iq@w)@b+bias)
    return preds
def predict_all(y,x,z,xq):
    models={}
    for style in range(3):
        runs=[net(y,x,z,xq,s,style) for s in (17,73,149,263)]
        for ep in runs[0]:
            models[f'panel_{style}_{ep}']=np.mean([r[ep] for r in runs],0)
    return models
def run():
    frame,y,x=train()
    ks=kernels(frame.index)
    kn=aux(frame)
    data=np.load('cv_run/oof.npz')
    masks,fold=data['masks'],data['fold']
    assert np.allclose(y,data['y'],equal_nan=True)
    obs=np.where(masks,y,np.nan)
    oof={'clip':data['1_10'],'votes':data['0_20']}
    for f in range(5):
        tr,te=np.where(fold!=f)[0],np.where(fold==f)[0]
        a,b=features(ks,tr,te,kn)
        z=obs[:,te].reshape(-1,y.shape[1])
        for name,p in predict_all(y[tr],a,z,np.tile(b,(len(masks),1))).items():
            oof.setdefault(name,np.zeros_like(obs))[:,te]=p.reshape(obs[:,te].shape)
        print(f,flush=True)
    np.savez_compressed(dest/'panel.npz',**oof)
if __name__=='__main__' and sys.argv[1]=='cv': run()
def scores():
    data=np.load('cv_run/oof.npz')
    m,y=data['masks'],data['y']
    wt=np.array([weights(v,np.isfinite(y)&~v) for v in m])/len(m)
    uniform=(wt>0)/np.sum(wt>0)
    return np.nan_to_num(y),wt,uniform
def report(models):
    y,w,u=scores()
    return pd.DataFrame([(k,loss(y,v,w),loss(y,v,u)) for k,v in models.items()],columns=['model','macro','micro']).sort_values('macro')
