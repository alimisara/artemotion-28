from multi import additional
from cv_st2 import *
from sklearn.decomposition import PCA
out=Path('semantic_run')
out.mkdir(exist_ok=True)
def views(names):
    with np.load(cache) as f:
        sem=pd.DataFrame(f['semantic'],index=f['paintings']).loc[names].to_numpy(dtype='f')
    return [visual(names),sem]
def prep(xs,tr,te,d):
    x,sem=xs
    stats=sem[tr]
    signals=((sem-stats.mean(0))/(stats.std(0)+1e-6)).clip(-4,4)
    pc=PCA(n_components=256,whiten=False,random_state=42,svd_solver='randomized').fit(x[tr])
    raw=pc.transform(x)
    projected=raw/np.maximum(pc.explained_variance_,1e-7)**.25
    projected/=projected[tr].std()
    v=np.hstack([projected.clip(-5,5),signals*(d/100)])
    return v[tr],v[te]
def obsfeat(y,pr,m):
    a=np.where(m,y-pr,0)
    n=m.sum(1,keepdims=True).astype('f')
    mu=a.sum(1,keepdims=True)/n
    sd=np.sqrt(np.maximum(0,(a*a).sum(1,keepdims=True)/n-mu*mu))
    return np.hstack([4*a,m,4*mu,4*sd,n/8]),mu,sd,n
def model(y,x,z,xq,kn,aux,seed):
    rng=np.random.default_rng(seed)
    n=y.shape[1]
    pr=((np.nansum(y,0)+3.5)/(np.isfinite(y).sum(0)+5)).astype('f')
    prior=logit(pr)
    k,count=kn
    t=(k/np.maximum(1,count)).astype('f')
    wt=np.where(np.isfinite(y),1,aux*count/5).astype('f')
    def init(a,b):return rng.normal(0,1/np.sqrt(a),(a,b)).astype('f')
    A,B,C,D=init(2*n+3,48),init(48,n),init(x.shape[1],56),init(56,n+1)
    bias=np.zeros(n,'f')
    slope=np.full(n,2.,'f')
    params=[A,B,C,D,bias,slope]
    moms=[0]*6
    vars_=[0]*6
    test=obsfeat(z,pr,np.isfinite(z))
    def drop(u,p):
        return (rng.random(u.shape)>p).astype('f')/(1-p)
    def forward(a,mu,im,train):
        xx=im*drop(im,.2) if train else im
        u=a@A
        v=xx@C
        v=v-v.mean(1,keepdims=True)
        sd=np.sqrt((v*v).mean(1,keepdims=True)+1e-5)
        v=v/sd
        su,sv=expit(u),expit(v)
        du=drop(u,.15) if train else 1
        dv=drop(v,.25) if train else 1
        h=u*su*du
        j=v*sv*dv
        r=j@D
        p=expit(prior+bias+mu*slope+.5*(h@B)+.35*r[:,:-1]+.25*r[:,-1:])
        if not train:return p
        e=(p-t[idx])*wt[idx]*(~m[idx])/len(idx)
        g=np.hstack([.35*e,.25*e.sum(1,keepdims=True)])
        gv=(g@D.T)*dv*sv*(1+v*(1-sv))
        gv=(gv-gv.mean(1,keepdims=True)-v*(gv*v).mean(1,keepdims=True))/sd
        gu=(.5*e@B.T)*du*su*(1+u*(1-su))
        return [a.T@gu,.5*h.T@e,xx.T@gv,j.T@g,e.sum(0),(mu*e).sum(0)]
    step=0
    pred={}
    for ep in range(1,41):
        m=mask(y,rng)
        a,mu,_,_=obsfeat(y,pr,m)
        for idx in np.array_split(rng.permutation(len(y)),10):
            grads=forward(a[idx],mu[idx],x[idx],True)
            step+=1
            for i,(param,g) in enumerate(zip(params,grads)):
                moms[i]=.9*moms[i]+.1*g
                vars_[i]=.999*vars_[i]+.001*g*g
                param-=.003*(moms[i]/(1-.9**step)/(np.sqrt(vars_[i]/(1-.999**step))+1e-8)+.03*param)
        if ep in (8,16,24,40):pred[ep]=forward(test[0],test[1],xq,False)
    return pred
def fit_models(y,x,z,xq,kn,aux):
    runs=[model(y,x,z,xq,kn,aux,s) for s in [17,73,149,263]]
    return {ep:np.mean([r[ep] for r in runs],0) for ep in runs[0]}
def correct(p,pr,z,gamma):
    _,_,sd,n=obsfeat(z,pr,np.isfinite(z))
    sd=np.where(n>1,sd*np.sqrt(n/np.maximum(n-1,1)),.19)
    w=gamma*(np.clip((n-4.75)/3.5,-1,1)+np.clip((.19-sd)/.19,-1,1))
    a=logit(p.clip(.01,.99))
    return expit(a+w*(a-logit(pr)))
def run():
    frame,y,_=train()
    xs=views(frame.index)
    k,n=additional(frame)
    folds=np.random.default_rng(8321).permutation(len(y))%5
    masks=np.stack([mask(y,np.random.default_rng(300+i)) for i in range(6)])
    obs=np.where(masks,y,np.nan)
    oof={}
    for f in range(5):
        tr,te=folds!=f,folds==f
        pr=(np.nansum(y[tr],0)+3.5)/(np.isfinite(y[tr]).sum(0)+5)
        z=obs[:,te].reshape(-1,y.shape[1])
        for d in [50,150,300]:
            a,b=prep(xs,tr,te,d)
            for aux in [.15,.5]:
                runs=fit_models(y[tr],a,z,np.tile(b,(len(masks),1)),(k[tr],n[tr]),aux)
                for ep,p in runs.items():
                    for gamma in [0,.04,.08]:
                        q=correct(p,pr,z,gamma)
                        oof.setdefault((d,aux,ep,gamma),np.zeros_like(obs))[:,te]=q.reshape(obs[:,te].shape)
        print('fold',f,flush=True)
    truth=np.nan_to_num(y)
    ok=np.isfinite(y)
    w=np.stack([weights(m,ok&~m) for m in masks])/len(masks)
    support=ok.sum(0)>=30
    sw=np.stack([weights(m&support,ok&~m&support) for m in masks])/len(masks)
    rows=[]
    for key,p in oof.items():
        rows.append([*key,loss(truth,p,w),loss(truth,p,sw)])
    scores=pd.DataFrame(rows,columns=['d','aux','ep','gamma','macro','supported'])
    scores['criterion']=(scores.macro+scores.supported)/2
    scores=scores.sort_values('criterion')
    scores.to_csv(out/'scores.csv',index=False)
    print(scores.head())
    spec=scores.iloc[0].to_dict()
    spec['dims']=[x.shape[1] for x in xs]
    (out/'locked.json').write_text(json.dumps(spec,indent=2))
if __name__=='__main__' and sys.argv[1]=='cv':run()
path=out/'ST2_Semantic.zip'
def predict():
    spec=json.loads((out/'locked.json').read_text())
    frame,y,_=train()
    d=load_phase('.','st2')
    src=d.drop_duplicates(['painting','source_language']).pivot(index='painting',columns='source_language',values='source_p_positive')
    obs=src.reindex(columns=frame.columns).to_numpy(dtype='f')
    i=src.index.get_indexer(d.painting)
    j=frame.columns.get_indexer(d.target_language)
    assert min(i)>=0 and min(j)>=0 and np.isnan(obs[i,j]).all()
    assert not set(frame.index)&set(src.index)
    xs=views(frame.index.append(src.index))
    assert spec['dims']==[a.shape[1] for a in xs]
    tr=np.arange(len(frame)+len(src))<len(frame)
    a,b=prep(xs,tr,~tr,int(spec['d']))
    p=fit_models(y,a,obs,b,additional(frame),spec['aux'])[int(spec['ep'])]
    pr=(np.nansum(y,0)+3.5)/(np.isfinite(y).sum(0)+5)
    q=correct(p,pr,obs,spec['gamma'])
    rows=d[KEYS['st2']].assign(p_positive=q[i,j].clip(.01,.99))
    write_submission(path,'st2',d,{'predictions.csv':rows})
    validate_zip(path,'st2',d)
    print(len(rows),hashlib.sha256(path.read_bytes()).hexdigest())
def evaluate_once():
    p=pd.read_csv(path)
    gold=groups('val').rename(columns={'language':'target_language'}).drop(columns='p_positive')
    v=load_phase('.','st2').merge(p,validate='one_to_one').merge(gold,validate='many_to_one')
    assert len(v)==len(p)
    stats=st2_scores(v,evaluation=False)
    stats.pop('by_target').to_csv(out/'languages.csv')
    stats.update(rows=len(v),languages=v.target_language.nunique(),paintings=v.painting.nunique())
    print(stats)
    (out/'result.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='predict':predict()
    if sys.argv[1]=='evaluate':evaluate_once()
