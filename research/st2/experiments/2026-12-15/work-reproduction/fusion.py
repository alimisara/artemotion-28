from multi import *
def combine(x,a,strength):
    return np.hstack([x,a[:,:3]*strength,a[:,3:]*.35*strength]).astype('f')
def fused(y,x,z,xq,kn,a,b):
    models={}
    for strength in [.3,.8,1.5]:
        runs=[aug(y,combine(x,a,strength),z,combine(xq,b,strength),True,s,kn,.35) for s in (17,73,149,263)]
        for ep in runs[0]:
            models[f'fuse_{strength}_{ep}']=np.mean([r[ep] for r in runs],0)
    return models
def run_fusion():
    frame,y,x=train()
    ks=kernels(frame.index)
    kn=aux(frame)
    k,n=additional(frame)
    data=np.load('cv_run/oof.npz')
    masks,fold=data['masks'],data['fold']
    obs=np.where(masks,y,np.nan)
    oof={}
    for f in range(5):
        tr,te=np.where(fold!=f)[0],np.where(fold==f)[0]
        a,b=features(ks,tr,te,kn)
        z=obs[:,te].reshape(-1,y.shape[1])
        for name,p in fused(y[tr],x[tr],z,np.tile(x[te],(len(masks),1)),(k[tr],n[tr]),a,np.tile(b,(len(masks),1))).items():
            oof.setdefault(name,np.zeros_like(obs))[:,te]=p.reshape(obs[:,te].shape)
    np.savez_compressed(dest/'fusion.npz',**oof)
    print(report(oof).head())
if __name__=='__main__' and sys.argv[1]=='cv': run_fusion()
