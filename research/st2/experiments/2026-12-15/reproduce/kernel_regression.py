"""Multitask kernel logistic ST2, plus domain-robust training, using Train masks only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit,logsumexp,logit
from scipy.linalg import eigh
from scipy.optimize import minimize
from common import *
from research.st2.model import SCENARIO,TARGET,simulate
from research.data import KEYS
K=KEYS['st2']; OUT=Path('st2dec15night'); L=len(lang)
BASE='combined|0.16|0.0'
anchor=pd.read_csv('ST2_Development_Calibration_Coherence_Experimentale_0.69215.zip').rename(columns={'p_positive':'anchor'})
oof=pd.read_csv('st2dec15pm/panel_temperature_oof.csv.gz').drop(columns='anchor').rename(columns={BASE:'anchor'})
assert set(tr.painting).isdisjoint(dev.targets.painting)

def vision(fn):
    z=np.load(fn,allow_pickle=False)
    x=pd.DataFrame(z['features'],index=z['paintings']).reindex(items).to_numpy(dtype='float32')
    obs=np.isfinite(x).all(1); x=np.nan_to_num(x); x/=np.linalg.norm(x,axis=1,keepdims=True).clip(.0001)
    return x @ x.T, obs
img=np.zeros((len(items),len(items)),np.float32); den=np.zeros_like(img)
for fn,w in [('siglip2_frozen_features.npz',.35),('openclip_frozen_features.npz',.30),('dinov2_280_st2_features.npz',.20),('dinov2_base_st2_features.npz',.15)]:
    sim,obs=vision(fn); valid=(obs[:,None]&obs[None,:])
    img+=w*valid*np.exp(4*(sim-1))
    den+=w*valid
img/=den.clip(.0001)

m0=pd.read_csv(REPO/'annotations/artelingo28_train_val.csv',usecols=['split','painting','art_style','genre'])
meta=m0.loc[m0.split.eq('train'),['painting','art_style','genre']].drop_duplicates().set_index('painting')
assert meta.index.is_unique and set(meta.index).isdisjoint(dev.targets.painting)
def panel(s,base):
    d=s.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    values=d.to_numpy(); shown=np.isfinite(values); n=shown.sum(1)
    assert n.min()>=1
    z=np.nan_to_num(values); v=(z-base)*shown
    avg=v.sum(1)/n; spread=np.sqrt(np.maximum((v*v).sum(1)/n-avg*avg,0))
    raw=z.sum(1)/n
    npos=((z>.75)&shown).sum(1)/n; nneg=((z<.25)&shown).sum(1)/n
    # No source sample size field is provided; approximate compatible denominator.
    denoms=np.arange(5,24)
    zz=z[:,:,None]*denoms
    ok=np.abs(zz-np.rint(zz))<=denoms*1.5e-6
    count=np.where(ok.any(2),5+ok.argmax(2),5)
    cm=(v*count).sum(1)/(shown*count).sum(1)
    feat=np.column_stack([avg*3.25,raw*2.25,spread*3.0,npos*.9,nneg*.9,cm*2.9,n/6])
    ids=np.array([xi[p] for p,m in d.index])
    out=s.targets[TARGET].copy()
    row=d.index.get_indexer(pd.MultiIndex.from_frame(out[SCENARIO])); col=out.target_language.map(il).to_numpy()
    assert (row>=0).all() and not shown[row,col].any()
    bc=np.log(base/(1-base))[None,:]
    # Analytic logit from shared debiased panel vote + marginal culture.
    offs=bc+(2.85*avg*n/(n+1.5))[:,None]
    return out,ids,feat,shown.astype(float),v,row,col,offs
def squared(X,Y):
    return np.maximum((X**2).sum(1)[:,None]+(Y**2).sum(1)-2*(X@Y.T),0)
def kernel(A,B,a,b):
    _,I,U,S,V,*_=A
    _,J,W,T,H,*_=B
    image=img[np.ix_(I[a],J[b])].astype(float)
    dv=squared(U[a],W[b])
    ds=squared(np.c_[S[a]*.20,V[a]],np.c_[T[b]*.20,H[b]])
    panel=np.exp(-.60*dv-.55*ds)
    return .24*panel+.30*image+.46*panel*image
def encode(A,B):
    rng=np.random.default_rng(918)
    _,idx,feat,*_=A
    n=len(idx)
    # Diversity across painting, sentiment, and panel count. All landmarks from fit only.
    landmarks=rng.choice(n,size=min(540,n),replace=False)
    K0=kernel(A,A,landmarks,landmarks)
    vals,vec=eigh(K0,check_finite=False)
    f=vec[:,vals>.001]/np.sqrt(vals[vals>.001])
    X=[]
    for q in (A,B):
        _,ids,v,*_=q
        extra=np.c_[v*.19, np.repeat(.18,len(v)), np.tanh(v[:,0])*v[:,2]*.20]
        tiles=[]
        for c in np.array_split(np.arange(len(ids)),max(1,int(np.ceil(len(ids)/850)))):
            tiles.append(kernel(q,A,c,landmarks)@f)
        X.append(np.c_[np.vstack(tiles),extra])
    return X

def grouped(names):
    # A Train-only domain taxonomy is used in the loss, never provided at inference.
    art=meta.reindex(names).art_style.fillna('unknown')
    counts=art.value_counts()
    art=art.where(art.map(counts).ge(28),'other')
    return pd.factorize(art,sort=True)[0]
def fit_model(X,p,n,offs,group,pen,rho):
    D=X.shape[1]; ww=np.minimum(2.,np.sqrt((n.sum(0).max()+30.)/(n.sum(0)+30.)))
    P=p*ww; N=n*ww
    gl=np.bincount(group,weights=N.sum(1)); q=gl/gl.sum()
    baseline=np.logaddexp(0,offs)*N-offs*P
    abase=np.bincount(group,weights=baseline.sum(1))/gl
    init=np.zeros((D,L+1))
    delta=np.full((D,L+1),pen)
    delta[:,0]=pen*.16
    delta[-1]*=.50
    def cost(w):
        W=w.reshape(D,L+1)
        z=(X@W[:,:1])+X@W[:,1:]+offs
        ll=np.logaddexp(0,z)*N-z*P
        R=np.bincount(group,weights=ll.sum(1))/gl-abase
        if rho>0:
            g=np.log(q)+rho*R; z0=logsumexp(g); g=np.exp(g-z0)
            loss=z0/rho
        else:
            g=q; loss=q@R
        u=(expit(z)*N-P)*(g[group]/gl[group])[:,None]
        return loss+.5*(delta*W*W).sum(),(X.T@np.c_[u.sum(1),u]+delta*W).ravel()
    res=minimize(cost,init.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-9,'gtol':7e-7})
    assert np.isfinite(res.fun),res.message
    print('fit pen',pen,'domain temperature',rho,'loss',round(res.fun,5),'niter',res.nit,flush=True)
    W=res.x.reshape(D,L+1)
    return lambda F,b: expit((F@W[:,:1])+F@W[:,1:]+b)

def attach(fit,s,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    tot=fit.groupby('language')[['k','n']].sum().reindex(lang).fillna(0)
    pr=(tot.k.to_numpy()+3.5)/(tot.n.to_numpy()+5)
    masks=simulate(fit,6,734)
    A=panel(masks,pr); B=panel(s,pr)
    x,y=encode(A,B)
    ra,I,a,b,h,i,j,off=A
    rb,J,c,e,t,r,g,off2=B
    p=np.zeros((len(I),L)); n=np.zeros_like(p)
    p[i,j]=masks.targets.k.to_numpy(); n[i,j]=masks.targets.n.to_numpy()
    groups=grouped([items[z] for z in I])
    for pen in (.012,.045):
        for rho in (0.,18.):
            cal=fit_model(x,p,n,off,groups,pen,rho)
            rb[f'kernel|{pen}|{rho}']=cal(y,off2)[r,g]
    tt=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    d=tt.merge(rb,on=TARGET,validate='many_to_one')
    if f is None:
        gt=allg.query("split=='val'").rename(columns={'language':'target_language'})
        d=d.merge(gt[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one').merge(anchor,on=K,validate='one_to_one')
        assert len(d)==2320 and d.painting.nunique()==83
    else:
        d=d.merge(oof.loc[oof.fold.eq(f)].drop(columns='fold'),on=K+['mask'],validate='one_to_one')
    assert len(d)==len(tt)
    return d

def arms(d):
    a=lg(d.anchor); ret={'anchor':d.anchor}
    for pen in (.012,.045):
        base=lg(d[f'kernel|{pen}|0.0'])
        dro=lg(d[f'kernel|{pen}|18.0'])
        for w in (.25,.55,1.):
            ret[f'kernel|{pen}|{w}']=expit((1-w)*a+w*base)
            ret[f'robust|{pen}|{w}']=expit((1-w)*a+w*dro)
            ret[f'robust_offset|{pen}|{w}']=expit(a+w*(dro-base))
    return ret
def main():
    sc=simulate(tr,4,815);cv=[];oo=[]
    for f,h in folds.groupby('fold'):
        fit=tr.loc[~tr.painting.isin(h.painting)]
        d=attach(fit,subset(sc,set(h.painting)),f)
        a=arms(d); z={k:score(d,p) for k,p in a.items()}
        assert abs(z['anchor']-[.6072527717560723,.6988282381009665,.6334839268421834][f])<1e-8
        oo.append(d[K+['mask']].assign(fold=f,**a))
        cv.append(z);print('fold',f,'anchor',z['anchor'],sorted(z.items(),key=lambda kv:kv[1])[:5],flush=True)
    m=pd.DataFrame(cv).mean()
    keys=['anchor']+[min((k for k in m.index if k.startswith(typ+'|')),key=lambda k:m[k]) for typ in ('kernel','robust','robust_offset')]
    print('Train locked',[(k,float(m[k])) for k in keys],flush=True)
    pd.concat(oo)[K+['mask','fold']+keys].to_csv(OUT/'kernel_oof.csv.gz',index=False)
    d=attach(tr,dev); a=arms(d)
    assert abs(score(d,a['anchor'])-.6921529262516751)<1e-8
    z={'cv':[{k:o[k] for k in keys} for o in cv], 'cv_mean':{k:float(m[k]) for k in keys}, 'dev':{k:score(d,a[k]) for k in keys}, 'dev_ci95':{k:ci(d,a[k],a['anchor']) for k in keys if k!='anchor'}}
    d[K+['k','n','source_p_positive']].assign(**{k:a[k] for k in keys}).to_csv(OUT/'kernel_scored.csv',index=False)
    (OUT/'kernel_result.json').write_text(json.dumps(z,indent=2))
    print(json.dumps(z,indent=2),flush=True)
if __name__=='__main__':main()
