"""Supervised retrieval distance from cross-painting vote-profile agreement."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from st2_latent_profiles import tr,dev,allg,items,xi,lang,il,folds,subset,ci,score,lg
from research.data import KEYS
from research.st2.model import SCENARIO,TARGET,simulate
K=KEYS['st2']
anchor=pd.read_csv('ST2_Development_DINO_Adapte_0.69265.zip').rename(columns={'p_positive':'anchor'})
oof=pd.read_csv('st2_dino_rank8_anchor_oof.csv.gz')
imgs=[]
for p in ('openclip_frozen_features.npz','siglip2_frozen_features.npz','dinov2_st2_features.npz'):
    a=np.load(p,allow_pickle=False)
    imgs.append(pd.DataFrame(a['features'],index=a['paintings']).reindex(items).to_numpy(float))
def vis(i):
    z=[]
    for x in imgs:
        ok=np.isfinite(x).all(1)
        f=PCA(n_components=20,whiten=True,svd_solver='randomized',random_state=42).fit(x[i[ok[i]]])
        o=np.zeros((len(x),20))
        o[ok]=np.clip(f.transform(x[ok]),-4,4)
        z.append(o)
    return np.column_stack(z)
def pair_dist(Z,r,s):
    rng=np.random.default_rng(470)
    i,j=rng.integers(len(Z),size=(2,125000))
    common=s[i]&s[j]; ct=common.sum(1)
    take=(ct>=3)&(i!=j)
    i,j,ct,common=i[take],j[take],ct[take],common[take]
    assert len(i)>30000
    diff=(r[i]-r[j])*common
    d=(.55*(diff**2).sum(1)/ct+.45*(diff.sum(1)/ct)**2)
    y=np.exp(-9*d)
    x=np.minimum((Z[i]-Z[j])**2,40)
    w=ct/ct.sum()
    center=np.ones(Z.shape[1])/Z.shape[1]/4
    def loss(co):
        dd=np.exp(-co[0]-x@co[1:])
        err=dd-y; reg=9.
        return np.sum(w*err**2)+reg*np.square(co[1:]-center).sum(),np.r_[-2*np.sum(w*err*dd),-2*x.T@(w*err*dd)+2*reg*(co[1:]-center)]
    mod=minimize(loss,np.r_[.2,center],jac=True,bounds=[(0,2)]+[(0,.12)]*len(center),method='L-BFGS-B',options={'gtol':1e-8,'maxiter':120})
    assert mod.success,(mod.message,mod.fun)
    return np.maximum(1e-5,mod.x[1:]),len(i)
def run(fit,sc,fold=None,development=False):
    k=fit.pivot(index='painting',columns='language',values='k').reindex(columns=lang).fillna(0)
    n=fit.pivot(index='painting',columns='language',values='n').reindex(index=k.index,columns=lang).fillna(0)
    I=np.array([xi[p] for p in k.index])
    k,n=k.to_numpy(),n.to_numpy();s=n>0
    p=(k.sum(0)+1)/(n.sum(0)+2)
    resid=(k-n*p)/(n+1.1)
    z=vis(I); w,count=pair_dist(z[I],resid,s)
    print('train pairs',count,'range of learned weights',w.min(),w.max(),flush=True)
    src=sc.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    a=src.to_numpy(); mask=np.isfinite(a).astype(float);a=np.nan_to_num(a-p)
    J=np.array([xi[x] for x,m in src.index])
    assert not np.intersect1d(I,J).size
    meet=mask@s.T;na=mask.sum(1)[:,None]
    raw=n>0
    share=np.divide(k,n,out=np.zeros_like(k),where=raw)
    r=(share-p)*raw
    compat=((a*a)@raw.T+mask@(r*r).T-2*a@r.T)/np.maximum(1,meet)
    kv=(np.exp(-10*np.maximum(compat,0)-.45*(na-meet)/na.clip(min=1))*meet/(1.25+meet))
    rows=sc.targets[TARGET].copy()
    ir=src.index.get_indexer(pd.MultiIndex.from_frame(rows[SCENARIO]))
    it=rows.target_language.map(il).to_numpy()
    assert (ir>=0).all() and not mask[ir,it].any()
    def dist(w):
        Z=z*np.sqrt(w)
        cc=(Z[J]**2).sum(1)[:,None]+(Z[I]**2).sum(1)-2*Z[J]@Z[I].T
        return np.maximum(0,cc)
    dw=dist(w); plain=dist(np.repeat(w.mean(),len(w)))
    for t in (1.5,4.0):
        for kind,d in [('plain',plain),('learned',dw)]:
            W=np.exp(-t*d)*kv
            # Shrink local estimates to the target-language prior at low support.
            q=(W@k+8*p)/(W@n+8)
            rows[f'{kind}-{t}']=q[ir,it]
    ts=sc.triples if len(sc.triples) else sc.sources.merge(sc.targets,on=SCENARIO,validate='many_to_many')
    o=ts.merge(rows,on=TARGET,validate='many_to_one')
    if development:
        g=allg.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(g[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor,on=K,validate='one_to_one');assert len(o)==2320 and o.painting.nunique()==83
    else:
        o=o.merge(oof.loc[oof.fold.eq(fold)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'}),on=K+['mask'],validate='one_to_one')
    assert len(o)==len(ts)
    return o
def arms(o):
    a=lg(o.anchor); p={'anchor':o.anchor}
    for t in (1.5,4.0):
        u,v=lg(o[f'learned-{t}']),lg(o[f'plain-{t}'])
        for w in (.2,.4):
            p[f'offset|{t}|{w}']=expit(a+w*(u-v))
            p[f'blend|{t}|{w}']=expit((1-w)*a+w*u)
    return p
if __name__=='__main__':
    sc=simulate(tr,4,815);cv=[];scores=[]
    for f,z in folds.groupby('fold'):
        h=set(z.painting);fit=tr.loc[~tr.painting.isin(h)]
        o=run(fit,subset(sc,h),fold=f)
        d=arms(o);cv.append({k:score(o,p) for k,p in d.items()})
        assert abs(cv[-1]['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][int(f)])<1e-8
        scores.append(o[K+['mask']].assign(fold=f,**d))
        print(f,sorted(cv[-1].items(),key=lambda k:k[1])[:4],flush=True)
    av=pd.DataFrame(cv).mean()
    keys=['anchor']+[min((k for k in av.index if k.startswith(t)),key=lambda k:av[k]) for t in ('blend','offset')]
    print('chosen on Train',[(k,av[k]) for k in keys],flush=True)
    o=run(tr,dev,development=True);d=arms(o)
    assert abs(score(o,o.anchor)-.6926519750332601)<1e-8
    z={'cv':[{k:void[k] for k in keys} for void in cv],'cv_mean':{k:float(av[k]) for k in keys},
      'dev':{k:score(o,d[k]) for k in keys},'dev_ci95':{k:ci(o,d[k],d['anchor']) for k in keys[1:]}}
    Path('st2_learned_metric_result.json').write_text(json.dumps(z,indent=2))
    o[K+['k','n','source_p_positive']].assign(**{k:d[k] for k in keys[1:]}).to_csv('st2_learned_metric_scored.csv',index=False)
    pd.concat(scores)[K+['mask','fold']+keys].to_csv('st2_learned_metric_oof.csv.gz',index=False)
    print(json.dumps(z,indent=2))
