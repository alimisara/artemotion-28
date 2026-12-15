from fusion import *
def choose():
    models={}
    for f in ['panel','multi','fusion']:
        models.update(dict(np.load(dest/(f+'.npz'))))
    y,w,u=scores()
    data=np.load('cv_run/oof.npz')
    masks,fold=data['masks'],data['fold']
    ok=np.isfinite(data['y'])
    # Downweight unstable pairs via an additional support-filtered objective.
    supported=ok.sum(0)>=30
    rw=np.array([weights(m&supported,ok&~m&supported) for m in masks])/len(masks)
    mix=(w+rw)/2
    table=report(models)
    table['supported']=[loss(y,models[k],rw) for k in table.model]
    table['selection']=(table.macro+table.supported)/2
    table=table.sort_values('selection')
    print(table.head(8))
    table.to_csv(dest/'candidates.csv',index=False)
    names=list(models)
    use=mix>0
    X=np.stack([logit(np.clip(models[k][use],.01,.99)) for k in names],axis=1).astype(float)
    t=np.broadcast_to(y,mix.shape)[use]
    def fit_stack(weight):
        wt=weight[use]/weight.sum()
        def obj(v):
            z=X@v[:-1]+v[-1]
            err=wt*(expit(z)-t)
            val=wt@(np.logaddexp(0,z)-z*t)
            penalty=.0006*(v[:-1]@v[:-1])+.01*v[-1]**2+.02*(v[:-1].sum()-1)**2
            return val+penalty,np.r_[X.T@err+.0012*v[:-1]+.04*(v[:-1].sum()-1),err.sum()+.02*v[-1]]
        opt=minimize(obj,np.r_[np.ones(len(names))/len(names),0],jac=True,bounds=[(0,1)]*len(names)+[(-.15,.15)],method='L-BFGS-B',options={'ftol':1e-12,'maxiter':500})
        assert opt.success
        return opt.x
    v=fit_stack(mix)
    q=np.zeros_like(mix)
    for f in range(5):
        co=fit_stack(mix*(fold!=f)[:,None])
        take=np.broadcast_to((fold==f)[:,None],mix.shape)[use]
        q[use] = np.where(take,expit(X@co[:-1]+co[-1]),q[use])
    best=table.iloc[0]
    stack_score=loss(y,q,mix)
    print('stack',stack_score,loss(y,q,w),loss(y,q,rw))
    if stack_score>=best.selection:
        v[:]=0
        v[names.index(best.model)]=1
    spec=dict(coefficients={k:float(a) for k,a in zip(names,v) if a>0},offset=float(v[-1]),stack_cv=stack_score,stack_macro=loss(y,q,w),stack_supported=loss(y,q,rw))
    print(spec)
    (dest/'selected.json').write_text(json.dumps(spec,indent=2))
if __name__=='__main__' and sys.argv[1]=='select':choose()
