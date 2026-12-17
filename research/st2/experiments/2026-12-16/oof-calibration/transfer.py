import numpy as np,pandas as pd,sys,json,hashlib
from pathlib import Path
from scipy.special import logit,expit
from cv_st2 import train,weights,loss,groups,load_phase,KEYS,write_submission,validate_zip,st2_scores
dest=Path('transfer')
dest.mkdir(exist_ok=True)
def L(p):return logit(np.clip(p,.01,.99))
def corrections(y,z,p):
    # y = training artworks only, z revealed shares, p predictions for hidden languages
    valid=np.isfinite(y)
    prior=(np.nansum(y,0)+5*.67)/(valid.sum(0)+5)
    centered=y-prior
    mean=np.nanmean(centered,1,keepdims=True)
    # Reliability from agreement with all other languages of the same artwork
    peers=(np.nansum(centered,1,keepdims=True)-centered)/(valid.sum(1,keepdims=True)-1)
    noise=(np.nansum((centered-peers)**2,0)+40*.06)/(valid.sum(0)+40)
    reliability=1/noise
    reliability/=reliability.mean()
    seen=np.isfinite(z)
    n=seen.sum(1,keepdims=True)
    residual=np.where(seen,z-prior,0)
    center=residual.sum(1,keepdims=True)/n
    robust=(residual@reliability/(seen@reliability))[:,None]
    spread=np.sqrt(np.sum(seen*(residual-center)**2,1,keepdims=True)/np.maximum(n-1,1))
    support=np.clip((n-5)/4,-1,1)
    agreement=np.where(n>1,np.clip((.2-spread)/.2,-1,1),0)
    a=L(p)
    b=L(prior)
    shift=a-b
    consensus=np.nanmean(shift,axis=1,keepdims=True)
    # Fixed transformations. All scales are tested only on Train.
    return dict(confidence=a,contrast=shift-consensus,common=consensus,
        prior=b-.8,reliability=5*(robust-center),agreement=shift*agreement,
        support=shift*support,coherence=shift*(agreement+support),
        dispersion=agreement,scarcity=support,
        surprise=5*center-consensus,tail=np.tanh(a)*np.maximum(abs(a)-1.5,0),
        curvature=a*np.exp(-a*a),interaction=agreement*(shift-consensus))
def run():
    frame,y,_=train()
    data=np.load('cv_run/oof.npz')
    assert np.allclose(y,data['y'],equal_nan=True)
    masks,fold=data['masks'],data['fold']
    ok=np.isfinite(y)
    support=ok.sum(0)>=30
    w=np.stack([weights(m,ok&~m) for m in masks])/len(masks)
    sw=np.stack([weights(m&support,ok&~m&support) for m in masks])/len(masks)
    target=np.nan_to_num(y)
    results=[]
    for source,key in [('panel','clip'),('panel','panel_2_20'),('multi','aug_0.35_10'),('fusion','fuse_0.3_15')]:
        p=np.where(ok&~masks,np.load('panel_run/'+source+'.npz')[key],np.nan)
        p0=np.nan_to_num(p,nan=.5)
        baseline=loss(target,p0,w)
        other=loss(target,p0,sw)
        shifts={}
        for f in range(5):
            te=fold==f
            z=np.where(masks[:,te],y[te],np.nan).reshape(-1,y.shape[1])
            local=corrections(y[~te],z,p[:,te].reshape(z.shape))
            for name,d in local.items():
                shifts.setdefault(name,np.zeros_like(p))[:,te]=np.broadcast_to(d,z.shape).reshape(p[:,te].shape)
        for name,d in shifts.items():
            for c in [-.25,-.1,-.05,.05,.1,.25]:
                q=expit(L(p0)+c*np.nan_to_num(d))
                results.append([key,name,c,baseline,loss(target,q,w)-baseline,loss(target,q,sw)-other])
    df=pd.DataFrame(results,columns=['proxy','rule','amount','baseline','delta','delta_supported'])
    df.to_csv(dest/'cv.csv',index=False)
    rank=df.groupby(['rule','amount']).agg(worst=('delta','max'),supported=('delta_supported','max'),avg=('delta','mean')).sort_values('avg')
    good=rank[(rank.worst<0)&(rank.supported<0)]
    print(good.head(8))
    rule,c=good.index[0] if len(good) else ('confidence',0)
    (dest/'lock.json').write_text(json.dumps(dict(rule=rule,amount=c)))
if __name__=='__main__' and sys.argv[1]=='cv':run()
path=dest/'ST2_Transfer.zip'
def apply():
    lock=json.loads((dest/'lock.json').read_text())
    frame,y,_=train()
    d=load_phase('.','st2')
    validate_zip('base69175.zip','st2',d)
    ref=d.merge(pd.read_csv('base69175.zip'),validate='one_to_one')
    assert ref.groupby(['painting','target_language']).p_positive.nunique().max()==1
    def matrix(col,field):
        return ref.drop_duplicates(['painting',col]).pivot(index='painting',columns=col,values=field).reindex(columns=frame.columns)
    src=matrix('source_language','source_p_positive')
    base=matrix('target_language','p_positive').reindex(index=src.index)
    assert not set(frame.index)&set(src.index)
    assert not (src.notna()&base.notna()).any().any()
    dlog=corrections(y,src.values,base.values)[lock['rule']]
    q=expit(L(base.values)+lock['amount']*dlog).clip(.01,.99)
    i=src.index.get_indexer(ref.painting)
    j=frame.columns.get_indexer(ref.target_language)
    assert min(i)>=0 and min(j)>=0
    rows=ref[KEYS['st2']].assign(p_positive=q[i,j])
    write_submission(path,'st2',d,{'predictions.csv':rows})
    validate_zip(path,'st2',d)
    print(len(rows),hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__' and sys.argv[1]=='predict':apply()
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
if __name__=='__main__' and sys.argv[1]=='evaluate': evaluate_once()
