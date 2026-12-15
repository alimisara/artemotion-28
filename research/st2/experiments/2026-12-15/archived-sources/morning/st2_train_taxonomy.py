"""Use only Train genre/style as auxiliary supervision; infer from pixels for every held painting."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.sparse import csr_matrix,hstack
from scipy.special import expit
from st2_spline_transfer import learn,encode
from st2_latent_profiles import kimg
from st2_continuous_posterior import tr,dev,allg,items,xi,lang,il,folds,subset,ci,score,lg,anchor,oof,views
from research.st2.model import SCENARIO,TARGET,simulate,priors
from research.data import KEYS
K=KEYS['st2']; OUT=Path('art_20261215/st2')
cols=['painting','split','genre','art_style']
meta0=pd.read_csv('repo/annotations/artelingo28_train_val.csv',usecols=cols)
meta=meta0.loc[meta0.split.eq('train'),cols].drop_duplicates()
del meta0
assert not meta.painting.duplicated().any()
assert set(meta.painting).isdisjoint(dev.targets.painting)
meta=meta.set_index('painting')
def teach(names):
    assert set(names)<=set(meta.index)
    jj=np.array([xi[x] for x in names])
    lab=meta.loc[names].copy()
    blocks=[]
    for col in ('genre','art_style'):
        fre=lab[col].value_counts()
        lb=lab[col].where(lab[col].map(fre).ge(22),'other')
        y=pd.get_dummies(lb,dtype=float).to_numpy()
        blocks.append(y)
    y=np.column_stack(blocks); mu=y.mean(0,keepdims=True)
    c=y-mu
    sigma=np.sqrt((c*c).mean(0)).clip(.19)
    KK=kimg[np.ix_(jj,jj)].astype(float)
    KK.flat[::len(jj)+1]+=1.0
    chol=cho_factor(KK,lower=True,check_finite=False)
    alpha=cho_solve(chol,c)
    all_x=mu+kimg[:,jj]@alpha
    LL=solve_triangular(chol[0],np.eye(len(jj)),lower=True)
    df=(LL*LL).sum(0)
    ih=cho_solve(chol,np.ones(len(jj)))
    # Exact leave-one-out predictions on each fitting painting, including the LOO mean.
    all_x[jj]=y-alpha/df[:,None] - (c/(len(jj)-1))*ih[:,None]/df[:,None]
    assert np.isfinite(all_x).all()
    return np.clip((all_x-mu)/sigma,-2.5,4.0)
def fit_and_predict(fit,s,fold=None):
    assert not set(fit.painting)&set(s.targets.painting)
    names=sorted(fit.painting.unique())
    v=views(np.array([xi[x] for x in names])); w=teach(names)
    pp,pool=priors(fit)
    a,x,_=encode(simulate(fit,7,671),pp,pool,v)
    b,y,_=encode(s,pp,pool,v)
    out=b[TARGET].copy()
    def expand(u,z,mode):
        x=w[u.painting.map(xi).to_numpy()]
        m=u.center.to_numpy()[:,None]
        h=np.column_stack([x*.40,m*x*.75])
        if mode:
            cat=np.eye(len(lang))[u.target_language.map(il).to_numpy()]
            h=np.c_[h,(x[:,None,:]*cat[:,:,None]*.15).reshape(len(u),-1)]
        return hstack([z,csr_matrix(h)],format='csr')
    for reg in (.003,.012):
        out[f'control-{reg}']=learn(x,y,a,reg)
        for mode in (0,1):
            out[f'teacher-{reg}-{mode}']=learn(expand(a,x,mode),expand(b,y,mode),a,reg)
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    obs=t.merge(out,on=TARGET,validate='many_to_one')
    if fold is None:
        g=allg.query("split=='val'").rename(columns={'language':'target_language'})
        obs=obs.merge(g[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one').merge(anchor,on=K,validate='one_to_one')
        assert len(obs)==2320 and obs.painting.nunique()==83
    else:
        o=oof.loc[oof.fold.eq(fold)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        obs=obs.merge(o,on=K+['mask'],validate='one_to_one')
    assert len(obs)==len(t)
    return obs

def arms(d):
    a=lg(d.anchor); ans={'anchor':d.anchor}
    for r in (.003,.012):
        z=d[f'control-{r}']
        for m in (0,1):
            c=d[f'teacher-{r}-{m}']
            for w in (.2,.4):
                ans[f'offset|{r}|{m}|{w}']=expit(a+w*(c-z))
                ans[f'blend|{r}|{m}|{w}']=expit((1-w)*a+w*c)
    return ans
if __name__=='__main__':
    s=simulate(tr,4,815); perf=[]
    for f, gs in folds.groupby('fold'):
        h=set(gs.painting); fit=tr.loc[~tr.painting.isin(h)]
        o=fit_and_predict(fit,subset(s,h),f); p=arms(o)
        r={k:score(o,x) for k,x in p.items()}
        assert np.isclose(r['anchor'],[.6081683189677297,.7000500353221498,.6336490770995477][f],atol=1e-9)
        perf.append(r); print(f,sorted(r.items(),key=lambda x:x[1])[:5],flush=True)
    A=pd.DataFrame(perf); m=A.mean()
    pick=min((k for k in m.index if k!='anchor'),key=lambda x:m[x])
    print('Locked before Development',pick, 'CV',float(m[pick]),flush=True)
    obs=fit_and_predict(tr,dev); P=arms(obs); assert abs(score(obs,P['anchor'])-.6926519750332601)<1e-8
    r={'selection':pick,'folds':A[['anchor',pick]].to_dict('list'),'cv_mean':m.to_dict(),
       'dev':{k:score(obs,P[k]) for k in ('anchor',pick)},'ci':ci(obs,P[pick],P['anchor'])}
    obs[K+['k','n','source_p_positive']].assign(anchor=obs.anchor,candidate=P[pick]).to_csv(OUT/'taxonomy_dev.csv',index=False)
    (OUT/'taxonomy_result.json').write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2),flush=True)
