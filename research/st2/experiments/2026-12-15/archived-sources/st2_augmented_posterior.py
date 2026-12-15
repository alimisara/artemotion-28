"""Controlled continuous-posterior test with low-count groups as auxiliary labels."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit, logsumexp, softmax
from scipy.optimize import minimize, check_grad
from sklearn.decomposition import PCA
from st2_latent_profiles import tr,dev,allg,items,xi,lang,il,folds,subset,ci,score,lg
from research.data import KEYS
from research.st2.model import SCENARIO,TARGET,simulate

anchor=pd.read_csv('ST2_Development_DINO_Adapte_0.69265.zip').rename(columns={'p_positive':'anchor'})
oof=pd.read_csv('st2_dino_rank8_anchor_oof.csv.gz')
imgs=[]
for p in ('openclip_frozen_features.npz','siglip2_frozen_features.npz','dinov2_st2_features.npz'):
    a=np.load(p,allow_pickle=False)
    v=pd.DataFrame(a['features'],index=a['paintings']).reindex(items).to_numpy(dtype=float)
    imgs.append(v)
from research.data import emotion_rows
raw=pd.read_csv('repo/annotations/artelingo28_train_val.csv',usecols=['split','painting','language','emotion'])
r=emotion_rows(raw.loc[raw.split.eq('train') & raw.painting.isin(tr.painting) & raw.language.isin(lang)])
weak=r.groupby(['painting','language']).positive.agg(k='sum',n='size').reset_index()
weak=weak.loc[weak.n.between(1,4)]
assert not set(weak.painting)&set(dev.targets.painting)
grid=np.linspace(-5.5,5.5,51)
L=len(lang)
def views(ix):
    f=[]
    for v in imgs:
        ok=np.isfinite(v).all(1)
        mod=PCA(n_components=20,whiten=True,svd_solver='randomized',random_state=220)
        mod.fit(v[ix[ok[ix]]])
        u=np.zeros((len(v),20))
        u[ok]=np.clip(mod.transform(v[ok]),-4,4)
        f.append(u)
    return np.column_stack(f)
def fit_model(d,images=True,free=True,check=False,extra=0.):
    if extra:
        w=weak.loc[weak.painting.isin(d.painting)].assign(k=lambda z:z.k*extra,n=lambda z:z.n*extra)
        d=pd.concat([d,w],ignore_index=True)
    pos=d.pivot(index='painting',columns='language',values='k').reindex(columns=lang).fillna(0)
    cnt=d.pivot(index='painting',columns='language',values='n').reindex(index=pos.index,columns=lang).fillna(0)
    k,n=pos.to_numpy(),cnt.to_numpy(); i=np.array([xi[p] for p in pos.index])
    mat=views(i) if images else np.zeros((len(items),0))
    X=mat[i]
    p0=lg((k.sum(0)+1)/(n.sum(0)+2))
    temper=.55
    def calc(v):
        a=v[:L];b=v[L:2*L];c=v[2*L:];mu=X@c
        z=a[:,None]+np.exp(b[:,None])*grid
        prior=-.5*(grid-mu[:,None])**2
        lq=prior-logsumexp(prior,axis=1,keepdims=True)
        vlik=temper*(k@z-n@np.logaddexp(0,z))
        joint=lq+vlik
        norm=logsumexp(joint,axis=1)
        post=np.exp(joint-norm[:,None]); baseline=np.exp(lq)
        dp=temper*(k.T@post-(n.T@post)*expit(z))
        da=dp.sum(1)+0
        db=(dp*(np.exp(b[:,None])*grid)).sum(1)
        dc=X.T@((post-baseline)@grid)
        N=len(X)
        pen=.009*np.square(a-p0).sum()+.025*np.square(b).sum()+.30*np.square(c).sum()
        val=-norm.mean()+pen
        grad=np.r_[-da/N+.018*(a-p0),-db/N+.05*b,-dc/N+.60*c]
        return val,grad
    x0=np.r_[p0,np.full(L,-.1),np.zeros(mat.shape[1])]
    if check:
        j=np.random.default_rng(197).normal(scale=.025,size=len(x0))+x0
        assert check_grad(lambda q:calc(q)[0],lambda q:calc(q)[1],j)<2e-5
    fit=minimize(calc,x0,jac=True,method='L-BFGS-B',bounds=[(-4,4)]*L+([(-1.4,.85)]*L if free else [(-.1,-.1)]*L)+[(-.45,.45)]*mat.shape[1],options={'maxiter':130,'ftol':1e-10})
    assert fit.success,(fit.message,fit.fun)
    a,b,c=fit.x[:L],fit.x[L:2*L],fit.x[2*L:]
    print('  fit',images,free,'L',round(fit.fun,5),'steps',fit.nit,flush=True)
    return a[:,None]+np.exp(b[:,None])*grid,mat@c

def build(fit,s,f=None,devsplit=False):
    assert not (set(fit.painting)&set(s.targets.painting))
    v=s.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    z=v.to_numpy()
    seen=np.isfinite(z).astype(float); values=np.nan_to_num(z)
    r=s.targets[TARGET].copy()
    row=v.index.get_indexer(pd.MultiIndex.from_frame(r[SCENARIO])); col=r.target_language.map(il).to_numpy()
    assert (row>=0).all() and not seen[row,col].any()
    pi=np.array([xi[p] for p,m in v.index])
    for name,w in [('base',0.),('low',.25),('high',.60)]:
        a,m=fit_model(fit,extra=w,check=(f==0 and name=='low'))
        prior=-.5*(grid-m[pi,None])**2
        evidence=values@a - seen@np.logaddexp(0,a)
        for t in (1.8,2.8,4.0):
            p=(softmax(prior+t*evidence,axis=1)@expit(a).T)[row,col]
            r[f'{name}-{t}']=p
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    o=t.merge(r,on=TARGET,validate='many_to_one')
    if devsplit:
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
    a=lg(o.anchor);d={'anchor':o.anchor}
    for t in (1.8,2.8,4.0):
        p=lg(o[f'low-{t}']);q=lg(o[f'high-{t}']);r=lg(o[f'base-{t}'])
        for w in (.20,.40):
            d[f'blend|{t}|{w}']=expit((1-w)*a+w*p)
            d[f'low|{t}|{w}']=expit(a+w*(p-r))
            d[f'high|{t}|{w}']=expit(a+w*(q-r))
    return d
if __name__=='__main__':
    sc=simulate(tr,4,815);cv=[];pred=[]
    for f,b in folds.groupby('fold'):
        hold=set(b.painting); fit=tr.loc[~tr.painting.isin(hold)]
        o=build(fit,subset(sc,hold),f=f)
        d=arms(o)
        cv.append({k:score(o,p) for k,p in d.items()})
        assert abs(cv[-1]['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][int(f)])<1e-8
        pred.append(o[KEYS['st2']+['mask']].assign(fold=f,**d))
        print(f,sorted(cv[-1].items(),key=lambda i:i[1])[:4],flush=True)
    av=pd.DataFrame(cv).mean().sort_values()
    ks=['anchor']+[min((k for k in av.index if k.startswith(t+'|')),key=lambda k:av[k]) for t in ('blend','low','high')]
    print('selected on Train',[(k,av[k]) for k in ks],flush=True)
    pd.concat(pred)[KEYS['st2']+['mask','fold']+ks].to_csv('st2_augmented_posterior_oof.csv.gz',index=False)
    o=build(tr,dev,devsplit=True); d=arms(o); assert abs(score(o,o.anchor)-.6926519750332601)<1e-8
    r={'cv':[{k:c[k] for k in ks} for c in cv],'cv_mean':{k:float(av[k]) for k in ks},
       'selected':min(ks[1:],key=lambda k:av[k]),'dev':{k:score(o,d[k]) for k in ks},
       'dev_ci95':{k:ci(o,d[k],d['anchor']) for k in ks[1:]}}
    Path('st2_augmented_posterior_result.json').write_text(json.dumps(r,indent=2))
    o[KEYS['st2']+['k','n','source_p_positive']].assign(**{k:d[k] for k in ks[1:]}).to_csv('st2_augmented_posterior_scored.csv',index=False)
    print(json.dumps(r,indent=2))
