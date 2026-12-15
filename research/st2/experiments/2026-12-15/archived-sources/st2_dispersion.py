"""Beta-binomial revealed-panel reliability, fitted on painting-disjoint Train."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit, logsumexp, softmax, betaln, digamma, gammaln
from scipy.optimize import minimize, check_grad
from st2_continuous_posterior import tr,dev,allg,items,xi,lang,il,folds,subset,ci,score,lg,anchor,oof,views
from research.data import KEYS
from research.st2.model import SCENARIO,TARGET,simulate

grid=np.linspace(-5,5,41)
L=len(lang)
def calc_panels(k,n,p,c,grad=False):
    a,b=p*c,(1-p)*c
    val=betaln(k+a,n-k+b)-betaln(a,b)
    if not grad: return val
    den=digamma(c)-digamma(n+c)
    ga=digamma(k+a)-digamma(a)+den
    gb=digamma(n-k+b)-digamma(b)+den
    return val, (ga-gb)*c*p*(1-p), ga*a+gb*b

def fit_model(d,mat,vary,check=False):
    paint=sorted(d.painting.unique())
    X=mat[[xi[p] for p in paint]]
    p_index={p:i for i,p in enumerate(paint)}
    by=[]
    for l in lang:
        ll=d.loc[d.language.eq(l)]
        by.append((ll.painting.map(p_index).to_numpy(),ll.k.to_numpy()[:,None],ll.n.to_numpy()[:,None]))
    base=lg(np.array([(k.sum()+1)/(n.sum()+2) for _,k,n in by]))
    def model(v):
        a,b,g=v[:L],v[L:2*L],v[2*L+1:3*L+1]
        return expit(a[:,None]+np.exp(b[:,None])*grid), np.exp(v[2*L]+g), X@v[3*L+1:]
    def fun(v):
        p,c,mu=model(v)
        pr=-.5*(grid-mu[:,None])**2
        pr-=logsumexp(pr,axis=1,keepdims=True)
        j=pr.copy(); pieces=[]
        for s,(rows,k,n) in enumerate(by):
            val,gz,gc=calc_panels(k,n,p[s],c[s],True)
            j[rows]+=val
            pieces.append((gz,gc))
        norms=logsumexp(j,axis=1); post=np.exp(j-norms[:,None]); N=len(paint)
        ga=np.zeros(L); gb=np.zeros(L); gc=np.zeros(L)
        for s,(rows,_,_) in enumerate(by):
            gz,gd=pieces[s]; h=post[rows]*gz
            ga[s]=-h.sum()/N; gb[s]=-(h*np.exp(v[L+s])*grid).sum()/N
            gc[s]=-(post[rows]*gd).sum()/N
        gx=-(X.T@((post-np.exp(pr))@grid))/N
        off=v-np.r_[base,np.full(L,-.1),np.log(10.),np.zeros(L+X.shape[1])]
        reg=np.r_[np.full(L,.009),np.full(L,.025),.015,np.full(L,.018),np.full(X.shape[1],.30)]
        return -norms.mean()+np.sum(reg*off**2),np.r_[ga,gb,gc.sum(),gc,gx]+2*reg*off
    init=np.r_[base,np.full(L,-.1),np.log(10.),np.zeros(L+X.shape[1])]
    if check:
        rng=np.random.default_rng(551)
        x=init+rng.normal(scale=.035,size=len(init)); z=rng.normal(size=len(init)); z/=np.linalg.norm(z)
        h=1e-5
        assert abs((fun(x+h*z)[0]-fun(x-h*z)[0])/(2*h)-fun(x)[1]@z)<1e-6
    fit=minimize(fun,init,jac=True,method='L-BFGS-B',bounds=[(-4,4)]*L+[(-1.4,.85)]*L+[(0,4.5)]+([(-1.5,1.5)] if vary else [(0,0)])*L+[(-.45,.45)]*X.shape[1],options={'maxiter':130,'ftol':5e-9,'gtol':3e-6})
    assert fit.success,(fit.message,fit.nit)
    p,c,_=model(fit.x)
    print('differential concentration',vary,'loss',round(fit.fun,6),'concentration range',float(c.min()),float(c.max()),flush=True)
    return p,c,mat@fit.x[3*L+1:]

def build(fit,s,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    mat=views(np.array([xi[p] for p in fit.painting.unique()]))
    q=s.targets[TARGET].copy()
    v=s.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    z=v.to_numpy()
    # Exact sizes are unavailable at inference. Integrate over possible
    # denominators using only Train panel-size frequencies and the given share.
    sizes=np.arange(1,max(24,int(fit.n.max()))+1)
    bysize=fit.groupby(['language','n']).size().unstack(fill_value=0).reindex(index=lang,columns=sizes,fill_value=0).to_numpy()
    pooled=1+np.sum(bysize,axis=0)
    masses=bysize+20*pooled/pooled.sum()
    masses/=masses.sum(axis=1,keepdims=True)
    idx=v.index.get_indexer(pd.MultiIndex.from_frame(q[SCENARIO])); col=q.target_language.map(il).to_numpy()
    assert (idx>=0).all() and np.isnan(z[idx,col]).all()
    pi=np.array([xi[p] for p,m in v.index])
    for vary,label in [(False,'shared'),(True,'language')]:
        p,c,m=fit_model(fit,mat,vary,check=(f==0 and vary))
        prior=-.5*(grid-m[pi,None])**2
        evidence=np.zeros_like(prior)
        for l in range(L):
            seen=np.isfinite(z[:,l])
            shares=z[seen,l,None]
            ks=np.rint(shares*sizes)
            feasible=np.abs(shares-ks/sizes)<1e-6
            assert feasible.any(axis=1).all()
            nn=sizes[None,:,None]; kk=ks[:,:,None]
            log_comb=gammaln(nn+1)-gammaln(kk+1)-gammaln(nn-kk+1)
            terms=calc_panels(kk,nn,p[l],c[l])+log_comb+np.log(masses[l])[None,:,None]
            evidence[seen]+=logsumexp(np.where(feasible[:,:,None],terms,-np.inf),axis=1)
        for t in (.75,1.,1.25):
            q[f'{label}-{t}']=(softmax(prior+t*evidence,axis=1)@p.T)[idx,col]
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    o=t.merge(q,on=TARGET,validate='many_to_one')
    if f is None:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor,on=KEYS['st2'],validate='one_to_one')
        assert len(o)==2320 and o.painting.nunique()==83
    else:
        a=oof.loc[oof.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        o=o.merge(a,on=KEYS['st2']+['mask'],validate='one_to_one')
    assert len(o)==len(t)
    return o
def arms(o):
    a=lg(o.anchor); d={'anchor':o.anchor}
    for t in (.75,1.,1.25):
        p=lg(o[f'language-{t}']); q=lg(o[f'shared-{t}'])
        for w in (.15,.30):
            d[f'offset|{t}|{w}']=expit(a+w*(p-q))
            d[f'blend|{t}|{w}']=expit((1-w)*a+w*p)
            d[f'control|{t}|{w}']=expit((1-w)*a+w*q)
    return d
if __name__=='__main__':
    sc=simulate(tr,4,815); cv=[]; preds=[]
    for f,b in folds.groupby('fold'):
        hold=set(b.painting); z=build(tr.loc[~tr.painting.isin(hold)],subset(sc,hold),f=f)
        p=arms(z); cv.append({k:score(z,v) for k,v in p.items()})
        assert abs(cv[-1]['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][int(f)])<1e-8
        preds.append(z[KEYS['st2']+['mask']].assign(fold=f,**p)); print(f,sorted(cv[-1].items(),key=lambda i:i[1])[:4],flush=True)
    av=pd.DataFrame(cv).mean()
    ks=['anchor']+[min((k for k in av.index if k.startswith(t+'|')),key=lambda k:av[k]) for t in ('blend','offset','control')]
    sel=min(ks[1:3],key=lambda k:av[k])
    print('Selected before Development:',sel,{k:float(av[k]) for k in ks},flush=True)
    pd.concat(preds)[KEYS['st2']+['mask','fold']+ks].to_csv('st2_dispersion_oof.csv.gz',index=False)
    o=build(tr,dev); d=arms(o)
    assert abs(score(o,d['anchor'])-.6926519750332601)<1e-8
    r={'cv':[{k:c[k] for k in ks} for c in cv],'cv_mean':{k:float(av[k]) for k in ks},'selected':sel,'dev':{k:score(o,d[k]) for k in ks},'dev_ci95':{k:ci(o,d[k],d['anchor']) for k in ks[1:]}}
    Path('st2_dispersion_result.json').write_text(json.dumps(r,indent=2))
    o[KEYS['st2']+['k','n','source_p_positive']].assign(**{k:d[k] for k in ks[1:]}).to_csv('st2_dispersion_scored.csv',index=False)
    print(json.dumps(r,indent=2),flush=True)
