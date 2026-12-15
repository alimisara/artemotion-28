"""Distill topic cues from official Train captions into an image-only ST2 predictor."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.random_projection import SparseRandomProjection
from sklearn.linear_model import LogisticRegression
from st2_latent_profiles import tr,dev,items,xi,gate,anchor,allg,folds,kimg,ci,score,lg,subset
from research.data import KEYS
from research.st2.model import simulate,priors,features,logistic_matrix,TARGET,SCENARIO
raw=pd.read_csv('repo/annotations/artelingo28_train_val.csv',usecols=['split','painting','language','caption','emotion'])
raw=raw.loc[raw.split.eq('train')&raw.painting.isin(tr.painting.unique())]
# Each language contributes equally to the training-only teacher document.
# A fixed hash/random projection leaves no fitted vocabulary from held-out paintings.
tok=HashingVectorizer(analyzer='char',ngram_range=(3,4),n_features=2**15,alternate_sign=False,norm='l2',
                     lowercase=True)
vec=SparseRandomProjection(n_components=64,dense_output=True,random_state=79)
sub=raw.groupby(['painting','language'],sort=True).caption.agg(lambda s:' '.join(s.fillna(''))).reset_index()
print('official train caption groups',len(sub),flush=True)
proj=vec.fit_transform(tok.transform(sub.caption.to_list()))
topics=pd.DataFrame(proj,index=sub.painting).groupby(level=0).mean().reindex(items).to_numpy()
emo=pd.crosstab(raw.painting,raw.emotion).reindex(items)
emo=emo.div(emo.sum(axis=1),axis=0).to_numpy()
def mapping(fit,d,teacher):
    ia=np.array([xi[p] for p in sorted(fit.painting.unique())]); ib=np.array([xi[p] for p in sorted(d.painting.unique())])
    assert not np.intersect1d(ia,ib).size
    # Feature reconstruction for each fitting artwork excludes the same artwork.
    labels=teacher[ia]; assert np.isfinite(labels).all()
    a=kimg[np.ix_(ia,ia)].astype('float64');a.flat[::len(a)+1]+=2
    f=cho_factor(a,lower=True)
    center=labels.mean(0)
    coef=cho_solve(f,labels-center)
    r=solve_triangular(f[0],np.eye(len(a)),lower=True,check_finite=False)
    di=(r*r).sum(0)
    between=(center-labels)/(len(a)-1)
    loo=labels-coef/di[:,None]+between*cho_solve(f,np.ones(len(a)))[:,None]/di[:,None]
    pred=center+kimg[np.ix_(ib,ia)]@coef
    u=np.zeros((len(items),labels.shape[1]))
    scale=np.maximum(loo.std(0),.003)
    mid=loo.mean(0)
    u[ia]=np.clip((loo-mid)/scale,-4,4)
    u[ib]=np.clip((pred-mid)/scale,-4,4)
    return u

def head(sc,fit,ho,isdev=False,f=None):
    pp,pool=priors(fit)
    a=features(sc,pp,pool);b=features(ho,pp,pool)
    mx=logistic_matrix(a,pp.index);my=logistic_matrix(b,pp.index)
    def reg(x,y):
        lr=LogisticRegression(C=.055,max_iter=230)
        lr.fit(np.vstack([x,x]),np.repeat([1,0],len(x)),sample_weight=np.r_[a.k,a.n-a.k])
        return lr.predict_proba(y)[:,1]
    d=b[TARGET].assign(votes=reg(mx,my))
    im=mapping(fit,b,topics)
    em=mapping(fit,b,emo)
    for k,zz in [('emotion',em),('topic',im),('combined',np.column_stack([im,em]))]:
        v,w=[zz[z.painting.map(xi)] for z in (a,b)]
        # Shared image signal plus shrunk target-language interactions.
        def design(r,u,c):
            hot=pd.get_dummies(pd.Categorical(r.target_language,categories=pp.index),dtype=float).to_numpy()
            return np.column_stack([c,.24*u,.10*(u[:,:,None]*hot[:,None,:]).reshape(len(r),-1)])
        d[k]=reg(design(a,v,mx),design(b,w,my))
    t=ho.triples if len(ho.triples) else ho.sources.merge(ho.targets,on=SCENARIO,validate='many_to_many')
    o=t.merge(d,on=TARGET,validate='many_to_one')
    if isdev:
         gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
         o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
         o=o.merge(anchor,on=KEYS['st2'],validate='one_to_one')
         assert len(o)==len(t)==2320
    else:
         o=o.merge(gate.loc[gate.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'}),
                 on=KEYS['st2']+['mask'],validate='one_to_one')
         assert len(o)==len(t)
    return o
def arms(o):
    a=lg(o.anchor);r={'anchor':o.anchor}
    for k in ('emotion','topic','combined'):
        p=lg(o[k]);q=lg(o.votes)
        for w in (.2,.4):
            r[f'blend|{k}|{w}']=expit((1-w)*a+w*p)
            r[f'offset|{k}|{w}']=expit(a+w*(p-q))
    return r
cv=[]; ss=simulate(tr,4,815)
for f,b in folds.groupby('fold'):
    ho=set(b.painting);fit=tr.loc[~tr.painting.isin(ho)]
    o=head(subset(ss,set(fit.painting)),fit,subset(ss,ho),f=f)
    cv.append({k:score(o,p) for k,p in arms(o).items()})
    assert abs(cv[-1]['anchor']-[.6086327850985142,.7012410435672096,.6341768652449263][int(f)])<1e-7
    print(f,sorted(cv[-1].items(),key=lambda k:k[1])[:4],flush=True)
av=pd.DataFrame(cv).mean().sort_values()
ks=['anchor']+[min((k for k in av.index if k.startswith(p)),key=lambda k:av[k]) for p in ('blend','offset')]
o=head(ss,tr,dev,True);pr=arms(o)
assert abs(score(o,o.anchor)-.6932202408789294)<1e-8
r={'cv':[{k:f[k] for k in ks} for f in cv],'cv_mean':{k:float(av[k]) for k in ks},'dev':{k:score(o,pr[k]) for k in ks},
   'dev_ci95':{k:ci(o,pr[k],pr['anchor']) for k in ks[1:]},
   'dev_control':{k:score(o,o[k]) for k in ('votes','emotion','topic','combined')}}
print(json.dumps(r,indent=2),flush=True)
Path('st2_caption_distill_result.json').write_text(json.dumps(r,indent=2))
o[KEYS['st2']+['source_p_positive','k','n']].assign(**{k:pr[k] for k in ks[1:]}).to_csv('st2_caption_distill_scored.csv',index=False)
