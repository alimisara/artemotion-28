"""Heteroskedastic beta-binomial regression on official painting-disjoint masks."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit,betaln,digamma
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from research.st2.model import simulate,from_phase,SCENARIO as S,TARGET as T
from research.data import KEYS
from research.submission import validate_zip,write_submission
from research.metrics import st2_scores
K=KEYS['st2']
OUT=Path('trial/beta_binomial')
G='tables/multilingual/dataset_eligible_group_votes.csv'
F='tables/multilingual/dataset_painting_fold_assignments.csv'
BANK='results/st2-visual-ablation/openclip_embeddings.npz'
RIDGE=.015
BLEND=.2

def data():
    return pd.read_csv(G).query("split=='train'").copy()

def select(s,names):
    return type(s)(s.sources[s.sources.painting.isin(names)],s.targets[s.targets.painting.isin(names)],s.triples)

def macro(s):
    d=s.sources.merge(s.targets,on=S,validate='many_to_many')
    count=d.groupby(['source_language','target_language']).painting.transform('size')
    d['w']=1/count/d.groupby('target_language').source_language.transform('nunique')/d.target_language.nunique()
    return d.groupby(T).w.sum()

def visuals(names, query, bank):
    with np.load(bank,allow_pickle=False) as b:
        ids=pd.Index(b['paintings']); x=b['x'].astype(float); z=b['semantic'].astype(float)
    i=ids.get_indexer(names); j=ids.get_indexer(query)
    assert ids.is_unique and min(i)>=0 and min(j)>=0
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    pca=PCA(n_components=16,whiten=True,random_state=30,svd_solver='randomized').fit(x[i])
    mean=z[i].mean(0); std=z[i].std(0).clip(1e-6)
    def fe(h):
        return np.column_stack([pca.transform(x[h]),(z[h]-mean)/std]).clip(-4,4)
    return pd.DataFrame(fe(i),index=names),pd.DataFrame(fe(j),index=query)

def encode(s,prior,langs,art):
    t=s.targets.copy().reset_index(drop=True)
    src=s.sources.copy()
    src['r']=src.source_p_positive-src.source_language.map(prior).fillna(prior.mean())
    p=src.pivot(index=S,columns='source_language',values='source_p_positive').reindex(columns=langs)
    a=src.pivot(index=S,columns='source_language',values='r').reindex(columns=langs)
    ix=pd.MultiIndex.from_frame(t[S]); P=p.reindex(ix).to_numpy(); A=a.reindex(ix).to_numpy()
    seen=np.isfinite(A); n=seen.sum(1); assert min(n)>0
    lang=langs.get_indexer(t.target_language); assert min(lang)>=0 and not seen[np.arange(len(t)),lang].any()
    L=np.eye(len(langs))[lang]
    m=np.nanmean(A,1); sd=np.nanstd(A,1); ext=np.nansum((P==0)|(P==1),1)/n
    A=np.nan_to_num(A); Z=art.loc[t.painting].to_numpy()
    off=logit(t.target_language.map(prior).to_numpy())+4*m
    X=np.column_stack([np.ones(len(t)),L,A*2,seen*.35,m*4,sd*4,n*.12,ext,
        L*m[:,None]*4,Z*.6,Z*m[:,None]*2,
        (L[:,:,None]*Z[:,None,:8]).reshape(len(t),-1)*.3])
    # Dispersion head uses panel disagreement, support, target identity
    # and low-dimensional image features; no hidden counts at inference.
    D=np.column_stack([np.ones(len(t)),L*.6,sd*4,n*.12,ext,m*4,Z[:,:8]*.4])
    return t,X,D,off

def learn(X,D,off,k,n,w,mode,check=False):
    w=w/w.sum(); y=k/n; d=X.shape[1]; e=D.shape[1]
    init=np.zeros(d+(e if mode=='beta' else 0))
    def fn(v):
        b=v[:d]; p0=expit(off+X@b); p=.001+.998*p0; dp=.998*p0*(1-p0)
        reg=.5*RIDGE*np.dot(b,b)
        if mode=='binomial':
            loss=-w@(y*np.log(p)+(1-y)*np.log1p(-p))
            grad=X.T@(w*(p-y)*dp/(p*(1-p)))+RIDGE*b
            return loss+reg,grad
        c=v[d:]; s=expit(-2+D@c); phi=2+78*s; dphi=78*s*(1-s)
        a=phi*p; z=phi*(1-p)
        value=betaln(k+a,n-k+z)-betaln(a,z)
        ga=digamma(k+a)-digamma(n+a+z)-digamma(a)+digamma(a+z)
        gb=digamma(n-k+z)-digamma(n+a+z)-digamma(z)+digamma(a+z)
        r=.025
        return -np.dot(w/n,value)+reg+.5*r*(c@c),np.r_[
            X.T@(-w/n*phi*(ga-gb)*dp)+RIDGE*b,
            D.T@(-w/n*(p*ga+(1-p)*gb)*dphi)+r*c]
    if check:
        rng=np.random.default_rng(30); v=rng.normal(0,.05,len(init)); z=rng.normal(size=len(init));z/=np.linalg.norm(z)
        h=1e-5; assert abs((fn(v+h*z)[0]-fn(v-h*z)[0])/(2*h)-fn(v)[1]@z)<1e-7
    opt=minimize(fn,init,method='L-BFGS-B',jac=True,options={'maxiter':220,'ftol':1e-11,'gtol':1e-7})
    assert opt.success,opt.message
    return opt.x[:d],(opt.x[d:] if mode=='beta' else None),int(opt.nit)

def fit_predict(g,s,q,bank,check=False,arms=('binomial','beta')):
    assert not set(g.painting)&set(q.targets.painting)
    sums=g.groupby('language')[['k','n']].sum()
    prior=(sums.k+3.5)/(sums.n+5); langs=pd.Index(sorted(prior.index))
    a,b=visuals(np.sort(s.targets.painting.unique()),np.sort(q.targets.painting.unique()),bank)
    r,X,D,o=encode(s,prior,langs,a); t,Y,E,p=encode(q,prior,langs,b)
    w=macro(s).reindex(pd.MultiIndex.from_frame(r[T])).to_numpy(); assert np.isfinite(w).all()
    pred={}; metrics={}
    for name in arms:
        co,disp,it=learn(X,D,o,r.k.to_numpy(),r.n.to_numpy(),w,name,check=check)
        pred[name]=(.001+.998*expit(p+Y@co)).clip(.01,.99)
        metrics[name]={'iterations':it}
        if disp is not None:
            phi=2+78*expit(-2+E@disp)
            metrics[name]['concentration_quantiles']=np.quantile(phi,[.1,.5,.9]).tolist()
    return t,pred,metrics

def cv(bank):
    from dot_cv import prepare
    from refine import adjust
    g=data(); ftable=pd.read_csv(F); d=prepare()
    d['reference']=expit(adjust(d.f_scale.to_numpy(),.5,1,.5)+.2*np.tanh(d.f_surprise.to_numpy())*d.f_prior.to_numpy()).clip(.01,.99)
    train=simulate(g,8,139); hold=simulate(g,4,815); report=[]
    for f in range(3):
        names=set(ftable[ftable.fold.eq(f)].painting); fit=g[~g.painting.isin(names)]
        r,p,info=fit_predict(fit,select(train,set(fit.painting)),select(hold,names),bank,check=(f==0))
        o=d[d.fold.eq(f)].merge(r[T].assign(**p),on=T,validate='many_to_one')
        assert len(o)==len(d[d.fold.eq(f)])
        w=o.w.to_numpy(); y=(o.k/o.n).to_numpy()
        loss=lambda p:float(-w@(y*np.log2(p)+(1-y)*np.log2(1-p)))
        a=o.reference.to_numpy(); row={'fold':f,'paintings':int(o.painting.nunique()),'reference':loss(a),'fit':info}
        for name in p:
            b=o[name].to_numpy()
            row[name]=loss(b);row[name+'_blend']=loss((1-BLEND)*a+BLEND*b)
        row['beta_offset']=loss(expit(logit(a)+BLEND*(logit(o.beta.to_numpy())-logit(o.binomial.to_numpy()))).clip(.01,.99))
        print(json.dumps(row),flush=True);report.append(row)
    assert abs(np.mean([r['reference'] for r in report])-.6456085250591584)<1e-10
    spec={'folds':report,'mean':{k:float(np.mean([r[k] for r in report])) for k in report[0] if k not in ('fold','paintings','fit')},
    'promote_blend':all(r['beta_blend']<min(r['reference'],r['binomial_blend']) for r in report),
    'promote_offset':all(r['beta_offset']<r['reference'] and r['beta']<r['binomial'] for r in report)}
    (OUT/'train.json').write_text(json.dumps(spec,indent=2)+'\n')

def predict(bank,phase,output,anchor=None):
    g=data(); ph=pd.read_csv(phase); q=from_phase(ph)
    t,p,info=fit_predict(g,simulate(g,8,139),q,bank)
    spec=json.loads((OUT/'train.json').read_text())
    if anchor is None:
        out=q.triples.merge(t[T].assign(p_positive=p['beta']),on=T,validate='many_to_one')[K+['p_positive']]
    else:
        assert spec['promote_blend'] or spec['promote_offset']
        validate_zip(anchor,'st2',ph)
        a=ph.merge(pd.read_csv(anchor),validate='one_to_one')
        z=q.triples.merge(t[T].assign(**p),on=T,validate='many_to_one').merge(a[K+['p_positive']],on=K,validate='one_to_one')
        pp=z.p_positive.to_numpy().clip(.01,.99)
        if spec['promote_blend']:
            pp=(1-BLEND)*pp+BLEND*z.beta.to_numpy()
        else:
            pp=expit(logit(pp)+BLEND*(logit(z.beta.to_numpy())-logit(z.binomial.to_numpy())))
        out=z[K].assign(p_positive=pp.clip(.01,.99))
    write_submission(output,'st2',ph,{'predictions.csv':out});validate_zip(output,'st2',ph)
    print(len(out),info)

def evaluate(phase,output):
    ph=pd.read_csv(phase);validate_zip(output,'st2',ph)
    g=pd.read_csv(G).query("split=='val'").rename(columns={'language':'target_language'})
    o=ph.merge(pd.read_csv(output),on=K,validate='one_to_one').merge(g[['painting','target_language','k','n']],validate='many_to_one')
    assert len(o)==2320 and o.painting.nunique()==83 and o.target_language.nunique()==21
    stats=st2_scores(o);stats.pop('by_target');print(stats)
    (OUT/'dev.json').write_text(json.dumps(stats,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['cv','predict','evaluate']);ap.add_argument('--bank',default=BANK)
    ap.add_argument('--phase',default='phase_inputs/dev/st2_test.csv');ap.add_argument('--output',default=str(OUT/'ST2_Beta.zip'));ap.add_argument('--anchor')
    a=ap.parse_args()
    if a.mode=='cv':cv(a.bank)
    elif a.mode=='predict':predict(a.bank,a.phase,a.output,a.anchor)
    else:evaluate(a.phase,a.output)
