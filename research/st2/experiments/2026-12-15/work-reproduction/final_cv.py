from fusion import *
def population(y,x,z,xq,kn,a,b):
    xx=combine(x,a,.3)
    qq=combine(xq,b,.3)
    runs=[aug(y,xx,z,qq,True,s,kn,.35,20) for s in [17,73,149,263,67,103,337,413,519,611,719,817]]
    return {str(ep):np.mean([r[ep] for r in runs],0) for ep in [10,12,15,20]}
def stability():
    frame,y,x=train()
    ks=kernels(frame.index)
    kn=aux(frame)
    k,n=additional(frame)
    fold=np.random.default_rng(1197).permutation(len(y))%5
    masks=np.stack([mask(y,np.random.default_rng(700+i)) for i in range(12)])
    obs=np.where(masks,y,np.nan)
    oof={}
    for f in range(5):
        tr,te=np.where(fold!=f)[0],np.where(fold==f)[0]
        a,b=features(ks,tr,te,kn)
        z=obs[:,te].reshape(-1,y.shape[1])
        for name,p in population(y[tr],x[tr],z,np.tile(x[te],(len(masks),1)),(k[tr],n[tr]),a,np.tile(b,(len(masks),1))).items():
            oof.setdefault(name,np.zeros_like(obs))[:,te]=p.reshape(obs[:,te].shape)
    truth=np.nan_to_num(y)
    ok=np.isfinite(y)
    support=ok.sum(0)>=30
    rows=[]
    for i,m in enumerate(masks):
        for name,p in oof.items():
            w=weights(m,ok&~m)
            sw=weights(m&support,ok&~m&support)
            rows.append([i,name,loss(truth,p[i],w),loss(truth,p[i],sw)])
    table=pd.DataFrame(rows,columns=['mask','epoch','macro','supported'])
    table.to_csv(dest/'repeat.csv',index=False)
    means=table.groupby('epoch')[['macro','supported']].mean()
    print(means)
    ep=means.mean(axis=1).idxmin()
    spec={'epoch':int(ep),'cv_macro':means.loc[ep,'macro'],'cv_supported':means.loc[ep,'supported'],'seeds':12}
    (dest/'locked.json').write_text(json.dumps(spec,indent=2))
if __name__=='__main__' and sys.argv[1]=='cv': stability()
path=dest/'ST2_Fusion_CV.zip'
def submit_file():
    spec=json.loads((dest/'locked.json').read_text())
    frame,y,x=train()
    d=load_phase('.','st2')
    src=d.drop_duplicates(['painting','source_language']).pivot(index='painting',columns='source_language',values='source_p_positive')
    obs=src.reindex(columns=frame.columns).to_numpy(dtype='f')
    i=src.index.get_indexer(d.painting)
    j=frame.columns.get_indexer(d.target_language)
    assert min(i)>=0 and min(j)>=0 and np.isnan(obs[i,j]).all()
    assert not set(frame.index)&set(src.index)
    ks=kernels(frame.index.append(src.index))
    a,b=features(ks,np.arange(len(frame)),len(frame)+np.arange(len(src)),aux(frame))
    p=population(y,x,obs,visual(src.index),additional(frame),a,b)[str(spec['epoch'])]
    rows=d[KEYS['st2']].assign(p_positive=p[i,j].clip(.01,.99))
    write_submission(path,'st2',d,{'predictions.csv':rows})
    validate_zip(path,'st2',d)
    print(len(rows),hashlib.sha256(path.read_bytes()).hexdigest())
def evaluate_once():
    p=pd.read_csv(path)
    gold=groups('val').rename(columns={'language':'target_language'}).drop(columns='p_positive')
    v=load_phase('.','st2').merge(p,validate='one_to_one').merge(gold,validate='many_to_one')
    assert len(v)==len(p)
    stats=st2_scores(v,evaluation=False)
    stats.pop('by_target').to_csv(dest/'languages.csv')
    stats.update(rows=len(v),languages=v.target_language.nunique(),paintings=v.painting.nunique())
    print(stats)
    (dest/'result.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='predict':submit_file()
    if sys.argv[1]=='evaluate':evaluate_once()
