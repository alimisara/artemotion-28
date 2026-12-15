"""Jointly fit visual means and multiple latent dimensions of voting agreement on Train."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from st2_continuous_posterior import tr,dev,allg,items,xi,lang,il,folds,subset,ci,score,lg,anchor,oof,views
from research.data import KEYS
from research.st2.model import SCENARIO,TARGET,simulate
K=KEYS['st2'];L=len(lang)
def model(fit, mat, rank, check=False):
    pk=fit.pivot(index='painting',columns='language',values='k').reindex(columns=lang)
    pn=fit.pivot(index='painting',columns='language',values='n').reindex(index=pk.index,columns=lang)
    k=pk.fillna(0).to_numpy(); n=pn.fillna(0).to_numpy(); mask=n>0
    pp=(1+k.sum(0))/(2+n.sum(0)); avec=lg(pp)
    V=mat[[xi[x] for x in pk.index]]; V=np.c_[np.ones(len(V)),V]; D=V.shape[1]
    count_noise=np.divide(pp*(1-pp),n,out=np.ones_like(n),where=mask)
    frac=k/np.maximum(n,1); N=len(V)
    grouped=[]
    # Group paintings by number of observations; no padded dummy likelihood coordinates.
    for width in sorted(set(mask.sum(1))):
        j=np.flatnonzero(mask.sum(1)==width)
        if not width:continue
        ix=np.where(mask[j])[1].reshape(len(j),width)
        idx=(j[:,None],ix)
        grouped.append((j,ix,frac[idx],count_noise[idx],np.eye(width)))
    def unpack(v):
        return v[:D*(L+1)].reshape(D,L+1),v[D*(L+1):D*(L+1)+L*rank].reshape(L,rank),v[-L:]
    def fun(v):
        B,U,g=unpack(v)
        mu=expit((V@B[:,:1])+V@B[:,1:]+avec)
        M=np.zeros_like(mu);dU=np.zeros_like(U); dg=np.zeros_like(g)
        var=np.exp(g); loss=0.
        for p,ix,y,err,I in grouped:
            u=U[ix]; e=y-mu[p[:,None],ix]
            noise=(var[ix]+.73*err)
            cov=u@u.transpose(0,2,1)+I[None,:,:]*noise[...,None]
            q=np.linalg.solve(cov,e[:,:,None])[...,0]; inv=np.linalg.inv(cov)
            loss+=.5*(np.linalg.slogdet(cov)[1]+(e*q).sum(1)).sum()/N
            G=inv-q[:,:,None]*q[:,None,:]
            np.add.at(dU,ix,(G@u)/N)
            np.add.at(dg,ix,.5*np.diagonal(G,axis1=1,axis2=2)*var[ix]/N)
            M[p[:,None],ix]=-q*mu[p[:,None],ix]*(1-mu[p[:,None],ix])/N
        dB=V.T@np.c_[M.sum(1),M]
        # Shared visual effects need less shrinkage than language-specific ones.
        RB=np.full(B.shape,.65);RB[:,0]=.24;RB[0]=.045
        Rg=.035;RU=.75
        loss+=.5*(np.sum(RB*B**2)+RU*np.sum(U**2)+Rg*np.sum((g-np.log(.018))**2))
        return loss,np.r_[(dB+RB*B).ravel(),(dU+RU*U).ravel(),dg+Rg*(g-np.log(.018))]
    rng=np.random.default_rng(77)
    U=.028*rng.normal(size=(L,rank));U[:,0]=.21
    init=np.r_[np.zeros(D*(L+1)),U.ravel(),np.log(np.full(L,.018))]
    if check:
        stim=rng.normal(size=len(init));stim/=np.linalg.norm(stim)
        h=.00001
        assert abs((fun(init+h*stim)[0]-fun(init-h*stim)[0])/(2*h)-fun(init)[1]@stim)<1e-5
    result=minimize(fun,init,jac=True,method='L-BFGS-B',bounds=[(-2,2)]*(D*(L+1)+L*rank)+[(-7,-1.8)]*L,options={'maxiter':180,'ftol':2e-8,'gtol':2e-5})
    assert result.success,(result.message,result.nit)
    B,U,g=unpack(result.x)
    print('fit rank',rank,'steps',result.nit,'loss',round(result.fun,5),flush=True)
    T=np.c_[np.ones(len(mat)),mat]
    return expit(T@B[:,:1]+T@B[:,1:]+avec),U,np.exp(g),pp

def evaluate_fit(fit,s,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    mat=views(np.array([xi[x] for x in sorted(fit.painting.unique())]))
    src=s.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    z=src.to_numpy(); obs=np.isfinite(z)
    pi=np.array([xi[p] for p,m in src.index]); ans=s.targets[TARGET].copy()
    row=src.index.get_indexer(pd.MultiIndex.from_frame(ans[SCENARIO])); col=ans.target_language.map(il).to_numpy()
    assert (row>=0).all() and not obs[row,col].any()
    # Replicate the exact fitting-side observation noise except for panel
    # sizes, which are not supplied for official rows. Use Train's mean
    # size per language and a share-based feasible denominator floor.
    n0=fit.groupby('language').n.mean().reindex(lang).to_numpy()
    ns=np.arange(5,25)
    prod=np.nan_to_num(z)[:,:,None]*ns
    floor=np.min(np.where(np.abs(prod-np.rint(prod))<1e-6*ns,ns,25),axis=2)
    news=np.maximum(n0[None],floor)
    for rank in (1,4):
        mu,U,var,pp=model(fit,mat,rank,check=(f==0 and rank==4))
        C=U@U.T
        v=mu[pi]
        for noise in (.65,1.15):
            out=v.copy()
            for width in sorted(set(obs.sum(1))):
                if not width:continue
                j=np.flatnonzero(obs.sum(1)==width)
                ix=np.where(obs[j])[1].reshape(len(j),width)
                idx=j[:,None],ix
                cov=C[ix[:,:,None],ix[:,None,:]]+np.eye(width)*((var[ix]+noise*pp[ix]*(1-pp[ix])/news[idx])[...,None])
                residual=z[idx]-v[idx]
                post=(C[:,ix].transpose(1,0,2)@np.linalg.solve(cov,residual[:,:,None]))[...,0]
                out[j]=v[j]+post
            ans[f'r{rank}-{noise}']=np.clip(out[row,col],.015,.985)
    triples=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    o=triples.merge(ans,on=TARGET,validate='many_to_one')
    if f is None:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor,on=K,validate='one_to_one')
        assert len(o)==2320 and o.painting.nunique()==83
    else:
        ar=oof.loc[oof.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        o=o.merge(ar,on=K+['mask'],validate='one_to_one')
    assert len(o)==len(triples)
    return o

def arms(o):
    a=lg(o.anchor); d={'anchor':o.anchor}
    for n in (.65,1.15):
        p,q=[lg(o[f'r{r}-{n}']) for r in (4,1)]
        for w in (.15,.35,.60):
            d[f'offset|{n}|{w}']=expit(a+w*(p-q))
            d[f'blend|{n}|{w}']=expit((1-w)*a+w*p)
            d[f'control|{n}|{w}']=expit((1-w)*a+w*q)
    return d

if __name__=='__main__':
    sc=simulate(tr,4,815); cv=[]; preds=[]
    for f,b in folds.groupby('fold'):
        hold=set(b.painting);o=evaluate_fit(tr.loc[~tr.painting.isin(hold)],subset(sc,hold),f=f);d=arms(o)
        cv.append({k:score(o,p) for k,p in d.items()})
        assert abs(cv[-1]['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][int(f)])<1e-8
        preds.append(o[K+['mask']].assign(fold=f,**d));print(f,sorted(cv[-1].items(),key=lambda a:a[1])[:4],flush=True)
    mean=pd.DataFrame(cv).mean()
    keys=['anchor']+[min((k for k in mean.index if k.startswith(t+'|')),key=lambda k:mean[k]) for t in ('blend','offset','control')]
    selected=min(keys[1:3],key=lambda k:mean[k])
    print('locked before Development',selected,{k:float(mean[k]) for k in keys},flush=True)
    pd.concat(preds)[K+['mask','fold']+keys].to_csv('st2_conditional_factors_oof.csv.gz',index=False)
    o=evaluate_fit(tr,dev);p=arms(o)
    assert abs(score(o,p['anchor'])-.6926519750332601)<1e-8
    r={'selected':selected,'cv':[{k:c[k] for k in keys} for c in cv],'cv_mean':{k:float(mean[k]) for k in keys},'dev':{k:score(o,p[k]) for k in keys},'dev_ci95':{k:ci(o,p[k],p['anchor']) for k in keys[1:]}}
    Path('st2_conditional_factors_result.json').write_text(json.dumps(r,indent=2))
    o[K+['k','n','source_p_positive']].assign(**{k:p[k] for k in keys[1:]}).to_csv('st2_conditional_factors_scored.csv',index=False)
    print(json.dumps(r,indent=2),flush=True)
