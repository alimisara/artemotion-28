"""ST2 language-vote/visual-patch co-attention on painting-disjoint official Train folds."""
from pathlib import Path
import json, math
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.decomposition import PCA
import inputs as m
from inputs import arrays,folds,dev,allg,ci,score,lg
from network import Model
from research.data import KEYS
from research.st2.model import SCENARIO,TARGET,simulate,priors
from torch import nn
from torch.nn import functional as F
import torch
K=KEYS['st2']; L=len(m.lang); OUT=Path('st2dec15cross'); OUT.mkdir(exist_ok=True)
oof=pd.read_csv('st2dec15pm/panel_temperature_oof.csv.gz').drop(columns='anchor').rename(columns={'combined|0.16|0.0':'anchor'})
anchor=pd.read_csv('ST2_Development_Calibration_Coherence_Experimentale_0.69215.zip').rename(columns={'p_positive':'anchor'})
cache=np.load('dinov2_st2_spatial_features.npz',allow_pickle=False)
orig=pd.Index(cache['paintings']).get_indexer(m.ids)
assert (orig>=0).all()
patch=cache['patch_mean'][orig]

def prepare(fit):
    d=m.prepare(fit)
    X=np.column_stack([d[k] for k in ('clip','siglip','dino')]).astype('float32')
    ids=np.array([m.ix[a] for a in sorted(fit.painting.unique())])
    p=PCA(n_components=24,whiten=True,svd_solver='randomized',random_state=884)
    p.fit(patch[ids].reshape(-1,patch.shape[-1]))
    P=p.transform(patch.reshape(-1,patch.shape[-1])).reshape(len(patch),9,24).clip(-4,4)
    return m.t(X),m.t(P)
def predict(fit,s,fitmasks):
    pr=priors(fit)[0].reindex(m.lang).to_numpy()
    X,P=prepare(fit)
    i,a,seen,conf,_,(k,n)=arrays(fit,fitmasks,True)
    j,b,mb,cb,idx,_=arrays(fit,s)
    q=s.targets[TARGET].copy()
    ri=idx.get_indexer(pd.MultiIndex.from_frame(q[SCENARIO])); ci2=q.target_language.map(m.li).to_numpy()
    assert (ri>=0).all() and not mb[ri,ci2].any()
    for cross in (False,True):
        capture={5:[],10:[]}
        for seed in (71,221):
            torch.manual_seed(seed); g=torch.Generator().manual_seed(seed)
            net=Model(pr,X.shape[1],cross)
            opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.075)
            for e in range(1,11):
                net.train()
                for qid in torch.randperm(len(i),generator=g).split(192):
                    # Only revealed votes get noise; hidden values remain masked.
                    av=a[qid]; ms=seen[qid]
                    noise=torch.randn(av.shape,generator=g)*.035
                    z,v=net(X[i[qid]],P[i[qid]],(av+noise*ms).clamp(0,1),ms,conf[qid])
                    nv=n[qid]; kv=k[qid]
                    loss=((F.softplus(z)*nv-z*kv).sum()+.27*(F.softplus(v)*nv-v*kv).sum())/nv.sum()
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
                if e in capture:
                    net.eval()
                    with torch.inference_mode():
                        Y=torch.cat([net(X[j[u]],P[j[u]],b[u],mb[u],cb[u])[0].sigmoid() for u in torch.arange(len(j)).split(192)]).numpy()
                    capture[e].append(Y[ri,ci2])
            print('trained',cross,seed,flush=True)
        for e,o in capture.items():q[f'p|{cross}|{e}']=np.mean(o,axis=0)
    return q
def build(fit,s,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    q=predict(fit,s,simulate(fit,5,247))
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    r=t.merge(q,on=TARGET,validate='many_to_one')
    if f is None:
        gt=allg.query("split=='val'").rename(columns={'language':'target_language'})
        r=r.merge(gt[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one').merge(anchor,on=K,validate='one_to_one')
        assert len(r)==2320 and r.painting.nunique()==83
    else:
        r=r.merge(oof.loc[oof.fold.eq(f)].drop(columns='fold'),on=K+['mask'],validate='one_to_one')
    assert len(r)==len(t)
    return r
def variants(r):
    a=lg(r.anchor); d={'anchor':r.anchor}
    for e in (5,10):
        q=lg(r[f'p|True|{e}']); p=lg(r[f'p|False|{e}'])
        for w in (.25,.50):
            d[f'crossblend|{e}|{w}']=expit((1-w)*a+w*q)
            d[f'controldata|{e}|{w}']=expit((1-w)*a+w*p)
            d[f'crossdelta|{e}|{w}']=expit(a+w*(q-p))
    return d
if __name__=='__main__':
    sc=simulate(m.tr,4,815); cv=[]; oo=[]
    for f,h in folds.groupby('fold'):
        hold=set(h.painting)
        checkpoint=OUT/f'fold_{f}_raw.csv.gz'
        held=m.subset(sc,hold)
        if checkpoint.exists():
            r=pd.read_csv(checkpoint)
            assert set(r.painting)==set(held.targets.painting) and not r.duplicated(K+['mask']).any()
            print('Resuming verified painting split',f,flush=True)
        else:
            r=build(m.tr.loc[~m.tr.painting.isin(hold)],held,f)
            temp=checkpoint.with_suffix('.tmp')
            r.to_csv(temp,index=False,compression='gzip')
            temp.replace(checkpoint)
        p=variants(r); q={k:score(r,z) for k,z in p.items()}
        assert abs(q['anchor']-[.6072527717560723,.6988282381009665,.6334839268421834][f])<1e-8
        cv.append(q);oo.append(r[K+['mask']].assign(fold=f,**p))
        print('Fold',f,sorted(q.items(),key=lambda x:x[1])[:4],flush=True)
    av=pd.DataFrame(cv).mean()
    keys=['anchor']+[min((k for k in av.index if k.startswith(z+'|')),key=lambda k:av[k]) for z in ('crossblend','controldata','crossdelta')]
    print('Train locked',[(k,float(av[k])) for k in keys],flush=True)
    pd.concat(oo)[K+['mask','fold']+keys].to_csv(OUT/'cross_oof.csv.gz',index=False)
    r=build(m.tr,dev); p=variants(r)
    assert abs(score(r,p['anchor'])-.6921529262516751)<1e-8
    res={'cv':[{k:x[k] for k in keys} for x in cv], 'cv_mean':{k:float(av[k]) for k in keys}, 'dev':{k:score(r,p[k]) for k in keys}, 'dev_ci95':{k:ci(r,p[k],p['anchor']) for k in keys if k!='anchor'}}
    r[K+['k','n','source_p_positive']].assign(**{k:p[k] for k in keys}).to_csv(OUT/'cross_scored.csv',index=False)
    (OUT/'cross_result.json').write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2),flush=True)
