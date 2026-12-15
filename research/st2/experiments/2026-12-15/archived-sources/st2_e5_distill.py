"""Out-of-fold test of Train multilingual caption semantics distilled from artwork pixels."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.sparse import csr_matrix,hstack
from scipy.special import expit
from st2_spline_transfer import learn,encode
from st2_continuous_posterior import tr,dev,allg,items,xi,lang,il,folds,subset,ci,score,lg,anchor,oof,views
from research.data import KEYS
from research.st2.model import SCENARIO,TARGET,simulate,priors
K=KEYS['st2']
bank=np.load('st2_train_caption_e5.npz', allow_pickle=False)
assert set(bank['paintings'])==set(tr.painting.unique()) and not set(bank['paintings'])&set(dev.targets.painting)
raw=pd.DataFrame(bank['features'], index=bank['paintings']).reindex(items).to_numpy()
def distill(i):
    from scipy.linalg import cho_factor,cho_solve,solve_triangular
    from st2_latent_profiles import kimg
    teach=PCA(n_components=25,whiten=True,svd_solver='randomized',random_state=711).fit_transform(raw[i]).clip(-4,4)
    ctr=teach.mean(0)
    Kmat=kimg[np.ix_(i,i)].astype(float)
    Kmat.flat[::len(i)+1]+=1.8
    fact=cho_factor(Kmat,lower=True)
    alpha=cho_solve(fact,teach-ctr)
    LL=solve_triangular(fact[0],np.eye(len(i)),lower=True)
    di=(LL*LL).sum(0)
    x=ctr+kimg[:,i]@alpha
    x[i]=teach-alpha/di[:,None]+((ctr-teach)/(len(i)-1))*cho_solve(fact,np.ones(len(i)))[:,None]/di[:,None]
    return StandardScaler().fit(x[i]).transform(x).clip(-4,4)

def predict(fit,s,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    i=np.array([xi[x] for x in sorted(fit.painting.unique())])
    v=views(i)
    col=distill(i)
    pp,pool=priors(fit);trsc=simulate(fit,8,613)
    r,x,_=encode(trsc,pp,pool,v);q,y,_=encode(s,pp,pool,v)
    def aug(r,z,selected):
        c=col[r.painting.map(xi)]
        center=r.center.to_numpy()[:,None]
        d=np.column_stack([.4*c,.5*c*center])
        if selected:
            hot=np.eye(len(lang))[r.target_language.map(il)]
            smaller=c[:,:9]
            d=np.column_stack([d,(.19*hot[:,:,None]*smaller[:,None,:]).reshape(len(r),-1)])
        return hstack([z,csr_matrix(d)],format='csr')
    out=q[TARGET].copy()
    for reg in (.0025,.01):
        out[f'base-{reg}']=learn(x,y,r,reg)
        out[f'teacher-{reg}']=learn(aug(r,x,True),aug(q,y,True),r,reg)
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    o=t.merge(out,on=TARGET,validate='many_to_one')
    if f is None:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor,on=K,validate='one_to_one')
        assert len(o)==2320 and o.painting.nunique()==83
    else:
        z=oof.loc[oof.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        o=o.merge(z,on=K+['mask'],validate='one_to_one')
    assert len(o)==len(t)
    return o
def arms(o):
    a=lg(o.anchor); d={'anchor':o.anchor}
    for r in (.0025,.01):
        p=o[f'teacher-{r}'];q=o[f'base-{r}']
        for w in (.15,.35,.60):
            d[f'offset|{r}|{w}']=expit(a+w*(p-q))
            d[f'blend|{r}|{w}']=expit((1-w)*a+w*p)
            d[f'control|{r}|{w}']=expit((1-w)*a+w*q)
    return d
if __name__=='__main__':
    sc=simulate(tr,4,815); cv=[]; preds=[]
    for f,b in folds.groupby('fold'):
        hold=set(b.painting);o=predict(tr.loc[~tr.painting.isin(hold)],subset(sc,hold),f=f);d=arms(o)
        cv.append({k:score(o,p) for k,p in d.items()})
        assert abs(cv[-1]['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][int(f)])<1e-8
        preds.append(o[K+['mask']].assign(fold=f,**d));print(f,sorted(cv[-1].items(),key=lambda a:a[1])[:4],flush=True)
    mean=pd.DataFrame(cv).mean()
    keys=['anchor']+[min((k for k in mean.index if k.startswith(t+'|')),key=lambda k:mean[k]) for t in ('blend','offset','control')]
    selected=min(keys[1:3],key=lambda k:mean[k])
    print('locked before Development',selected,{k:float(mean[k]) for k in keys},flush=True)
    pd.concat(preds)[K+['mask','fold']+keys].to_csv('st2_e5_distill_oof.csv.gz',index=False)
    o=predict(tr,dev);p=arms(o);assert abs(score(o,p['anchor'])-.6926519750332601)<1e-8
    r={'selected':selected,'cv':[{k:c[k] for k in keys} for c in cv],'cv_mean':{k:float(mean[k]) for k in keys},'dev':{k:score(o,p[k]) for k in keys},'dev_ci95':{k:ci(o,p[k],p['anchor']) for k in keys[1:]}}
    Path('st2_e5_distill_result.json').write_text(json.dumps(r,indent=2))
    o[K+['k','n','source_p_positive']].assign(**{k:p[k] for k in keys[1:]}).to_csv('st2_e5_distill_scored.csv',index=False)
    print(json.dumps(r,indent=2),flush=True)
