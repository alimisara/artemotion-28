"""Alternative Bayesian vote conditioning: exact binomial likelihood, logistic-normal latent panels."""
from panel_cov import *
from numpy.polynomial.hermite import hermgauss
from scipy.special import logit
from scipy.optimize import newton

gx,gw=hermgauss(9);gw/=np.sqrt(np.pi)
def logistic_gaussian(mu,vr):
    return expit(mu[...,None]+np.sqrt(2*np.maximum(vr,0))[...,None]*gx)@gw

def infer_binomial(mu,prior,src,scale):
    obs=np.isfinite(src)
    V=np.nan_to_num(src)
    E=np.abs(V[...,None]*NOBS-np.rint(V[...,None]*NOBS))
    ok=E<=NOBS*.0000015
    N=np.where(ok.any(-1),5+ok.argmax(-1),5)
    P=mu.copy()
    for t in range(len(src)):
        S=np.flatnonzero(obs[t])
        if not len(S): continue
        # Delta-method covariance on the log-odds scale, with regularized tail slope.
        deriv=np.maximum(mu[t]*(1.-mu[t]),.10)
        cov=prior/np.outer(deriv,deriv)
        diag=np.diag(cov)
        beta=logit(mu[t])
        # Center latent mean so the *probability* marginal recovers the image predictor.
        for _ in range(3):
            rp=expit(beta[:,None]+np.sqrt(2*diag)[:,None]*gx)
            gradient=(rp*(1-rp))@gw
            beta+=np.clip((mu[t]-rp@gw)/np.maximum(gradient,.01),-.5,.5)
        C=cov[np.ix_(S,S)]
        ic=cho_solve(cho_factor(C,lower=True),np.eye(len(S)))
        loc=beta[S].copy()
        ns=N[t,S]*scale; ys=src[t,S]
        for i in range(7):
            p=expit(loc)
            Q=ic+np.diag(ns*p*(1-p))
            grad=ic@(loc-beta[S])+ns*(p-ys)
            d=cho_solve(cho_factor(Q,lower=True),grad)
            loc-=np.clip(d,-1.25,1.25)
            if np.max(np.abs(d))<1e-5: break
        p=expit(loc); L=cho_factor(ic+np.diag(ns*p*(1-p)),lower=True)
        U=cov[:,S]@ic
        pv=diag-np.sum(U*cov[:,S],axis=1)+np.sum(U*cho_solve(L,U.T).T,axis=1)
        P[t]=logistic_gaussian(beta+U@(loc-beta[S]),pv)
    return P.clip(.015,.985)

def build2(fit,s,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    k,n,J=counts(ann.loc[ann.painting.isin(fit.painting)])
    v=s.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    Z=v.to_numpy(); q=s.targets[TARGET].copy()
    row=v.index.get_indexer(pd.MultiIndex.from_frame(q[SCENARIO])); col=q.target_language.map(il).to_numpy()
    assert (row>=0).all() and not np.isfinite(Z[row,col]).any()
    T=np.array([xi[p] for p,z in v.index])
    P,Q=visual_cv(k,n,J,T,1.2)
    C,D=fitcov(P,k,n,.8)
    for scl in (.6,1.):
        q[f'exact|{scl}']=infer_binomial(Q,C,Z,scl)[row,col]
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

def variants2(d):
    a=lg(d.anchor); out={'anchor':d.anchor}
    for scl in (.6,1.):
        z=lg(d[f'exact|{scl}'])
        for w in (.30,.60,1.):
            out[f'exact|{scl}|{w}']=expit((1-w)*a+w*z)
    return out

if __name__=='__main__':
    sc=simulate(tr,4,815);cv=[]
    for f,b in folds.groupby('fold'):
        h=set(b.painting)
        o=build2(tr.loc[~tr.painting.isin(h)],subset(sc,h),f)
        z={k:score(o,p) for k,p in variants2(o).items()}
        assert abs(z['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][f])<1e-8
        cv.append(z)
        print('Fold',f,'anchor',z['anchor'],'best',sorted(z.items(),key=lambda i:i[1])[:3],flush=True)
    av=pd.DataFrame(cv).mean()
    sel=min([i for i in av.index if i!='anchor'],key=lambda i:av[i])
    print('Selection locked on Train:',sel,av[sel],flush=True)
    o=build2(tr,dev);z=variants2(o); assert abs(score(o,z['anchor'])-.6926519750332601)<1e-8
    key=['anchor',sel]
    r={'selection':sel,'cv':[{k:x[k] for k in key} for x in cv], 'cv_mean':{k:float(av[k]) for k in key}, 'dev':{k:score(o,z[k]) for k in key}, 'dev_ci95':{sel:ci(o,z[sel],z['anchor'])}}
    (OUT/'panel_binomial_result.json').write_text(json.dumps(r,indent=2))
    o[K+['k','n']].assign(anchor=z['anchor'],**{sel:z[sel]}).to_csv(OUT/'panel_binomial_scored.csv',index=False)
    print(json.dumps(r,indent=2),flush=True)
