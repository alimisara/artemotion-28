"""Cross-fitted image prior + EM covariance for partially observed comparative vote panels."""
from pathlib import Path
import json
from scipy.linalg import cho_factor,cho_solve
from sklearn.model_selection import KFold
from common import *
anchor,oof=initial_predictions()
kimg=reference_kernel()
from research.metrics import vote_log_loss
ann=official_train_counts()
K=KEYS['st2']; OUT=Path('st2dec15pm')
PAINT=set(tr.painting)
assert PAINT.isdisjoint(dev.targets.painting)
NOBS=np.arange(5,31)

def counts(data):
    kp=data.pivot(index='painting',columns='language',values='k').reindex(columns=lang).fillna(0.)
    np_=data.pivot(index='painting',columns='language',values='n').reindex(index=kp.index,columns=lang).fillna(0.)
    return kp.values,np_.values,np.array([xi[p] for p in kp.index])

def estimate_prior(p,n,J,test,pen):
    pool=(p.sum(0)+3.5)/(n.sum(0)+5.)
    # Pool a painting-wide effect and regularize a separate language contrast.
    row=np.maximum(n.sum(1),1)
    local=((p-n*pool).sum(1)/row)
    KT=kimg[np.ix_(J,J)].astype(float)
    KQ=kimg[np.ix_(test,J)].astype(float)
    coeff=cho_solve(cho_factor(KT+np.diag(2.5*pen+35/row),lower=True),local)
    u=KT@coeff; v=KQ@coeff
    out=np.repeat(pool[None,:],len(test),axis=0)+.85*v[:,None]
    for l in range(len(pool)):
        h=n[:,l]>0
        p0=p[h,l]/n[h,l]
        A=KT[np.ix_(h,h)].copy()
        A.flat[::len(A)+1]+=pen+(4/n[h,l])
        coef=cho_solve(cho_factor(A,lower=True),p0-pool[l]-.85*u[h])
        out[:,l]+=KQ[:,h]@coef
    return out.clip(.07,.93)

def visual_cv(p,n,J,T,pen):
    X=np.zeros_like(p)
    for f,h in KFold(4,shuffle=True,random_state=370).split(J):
        X[h]=estimate_prior(p[f],n[f],J[f],J[h],pen)
    Q=estimate_prior(p,n,J,T,pen)
    return X,Q

def positive(C,eps=.001):
    e,v=np.linalg.eigh(C)
    return (v*np.maximum(e,eps))@v.T

def fitcov(mu,k,n,noise_scale):
    L=n.shape[1]
    Z=np.divide(k,n,out=np.zeros_like(k),where=n>0)-mu
    VR=mu*(1-mu)/np.maximum(n,1)*noise_scale
    mask=n>0; G=np.eye(L)
    ix=[]
    for h in range(len(mu)):
        S=np.flatnonzero(mask[h])
        ix.append((S,Z[h,S],VR[h,S]))
    raw=(Z*mask).T@(Z*mask)/np.maximum(mask.astype(float).T@mask,1)
    common=max(.001,np.mean(raw[~G.astype(bool)]))
    base=np.full((L,L),common); base.flat[::L+1]=np.maximum(raw.diagonal()-.032,.012)
    base=positive(base)
    C=base.copy()
    for _ in range(18):
        tot=np.zeros_like(C)
        for S,z,v in ix:
            A=C[np.ix_(S,S)].copy()
            A.flat[::len(A)+1]+=v
            H=cho_solve(cho_factor(A,lower=True),C[S])
            m=z@H
            tot+=np.outer(m,m)+C-C[:,S]@H
        C=positive((tot+35*base)/(len(mu)+35))
    v=C.diagonal().copy()
    w=np.sqrt(v)
    rho=float(np.mean((C/np.outer(w,w))[~G.astype(bool)]))
    D=np.outer(w,w)*max(0,rho)
    D.flat[::L+1]=v
    return C,D

def predict_matrix(mu,C,D,z):
    obs=np.isfinite(z)
    # Only information derivable from allowed 6-decimal p is used. For ambiguous
    # fractions use the smallest compatible integer panel >= 5, uniformly in both splits.
    V=np.nan_to_num(z)
    E=np.abs(V[...,None]*NOBS-np.rint(V[...,None]*NOBS))
    ok=E<=NOBS*.0000015
    N=np.where(ok.any(-1),5+ok.argmax(-1),5)
    res={}
    for w,cv in [('full',C),('diag',D)]:
        for scale in (.6,1.):
            P=mu.copy()
            for t in range(len(z)):
                S=np.flatnonzero(obs[t])
                if not len(S):
                    continue
                p=mu[t,S]
                r=p*(1-p)/N[t,S]*scale
                A=cv[np.ix_(S,S)].copy()
                A.flat[::len(A)+1]+=r
                P[t]+=cv[:,S]@cho_solve(cho_factor(A,lower=True),z[t,S]-p)
            res[f'{w}|{scale}']=P.clip(.025,.975)
    return res,obs

def build(fit,s,f=None):
    hold=set(s.targets.painting)
    assert not set(fit.painting)&hold
    data=ann.loc[ann.painting.isin(fit.painting)].copy()
    k,n,J=counts(data)
    v=s.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    q=s.targets[TARGET].copy()
    row=v.index.get_indexer(pd.MultiIndex.from_frame(q[SCENARIO])); col=q.target_language.map(il).to_numpy()
    T=np.array([xi[p] for p,z in v.index])
    for hp in (1.2,4.):
        P,Q=visual_cv(k,n,J,T,hp)
        C,D=fitcov(P,k,n,.8)
        pred,obs=predict_matrix(Q,C,D,v.to_numpy())
        assert (row>=0).all() and not obs[row,col].any()
        for key,value in pred.items():
            q[f'{hp}|{key}']=value[row,col]
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    r=t.merge(q,on=TARGET,validate='many_to_one')
    if f is None:
        g=allg.query("split=='val'").rename(columns={'language':'target_language'})
        r=r.merge(g[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one').merge(anchor,on=K,validate='one_to_one')
        assert len(r)==2320 and r.painting.nunique()==83
    else:
        a=oof.loc[oof.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        r=r.merge(a,on=K+['mask'],validate='one_to_one')
    assert len(r)==len(t)
    return r

def variants(d):
    a=lg(d.anchor)
    out={'anchor':d.anchor}
    for hp in (1.2,4.):
        for scale in (.6,1.):
            h=lg(d[f'{hp}|full|{scale}'])
            b=lg(d[f'{hp}|diag|{scale}'])
            for w in (.25,.60,1.):
                out[f'contrast|{hp}|{scale}|{w}']=expit(a+w*(h-b))
                out[f'blend|{hp}|{scale}|{w}']=expit((1-w)*a+w*h)
    return out

if __name__=='__main__':
    sc=simulate(tr,4,815);cv=[]
    for f,b in folds.groupby('fold'):
        h=set(b.painting)
        o=build(tr.loc[~tr.painting.isin(h)],subset(sc,h),f)
        z={k:score(o,p) for k,p in variants(o).items()}
        assert abs(z['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][f])<1e-8
        cv.append(z)
        print('Fold',f,'anchor',z['anchor'],'best',sorted(z.items(),key=lambda i:i[1])[:4],flush=True)
    av=pd.DataFrame(cv).mean()
    winners=[min([i for i in av.index if i.startswith(j)],key=lambda i:av[i]) for j in ('blend','contrast')]
    print('Selection locked on Train:',[(k,av[k]) for k in winners],flush=True)
    o=build(tr,dev);z=variants(o); assert abs(score(o,z['anchor'])-.6926519750332601)<1e-8
    r={'cv':[{k:x[k] for k in ['anchor']+winners} for x in cv], 'cv_mean':{k:float(av[k]) for k in ['anchor']+winners}, 'dev':{k:score(o,z[k]) for k in ['anchor']+winners}, 'dev_ci95':{k:ci(o,z[k],z['anchor']) for k in winners}}
    (OUT/'panel_cov_result.json').write_text(json.dumps(r,indent=2))
    o[K+['k','n']].assign(anchor=z['anchor'],**{k:z[k] for k in winners}).to_csv(OUT/'panel_cov_scored.csv',index=False)
    print(json.dumps(r,indent=2),flush=True)
