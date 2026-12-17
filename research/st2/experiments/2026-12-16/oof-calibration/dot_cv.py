import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,json,sys,hashlib
from pathlib import Path
from scipy.special import expit,logit
from scipy.optimize import minimize
from research.data import load_phase,KEYS
from research.submission import validate_zip,write_submission
from research.metrics import st2_scores
folder=Path('research/st2/experiments/2026-12-15/title-offset-06917')
dest=Path('dot_run')
dest.mkdir(exist_ok=True)
K=KEYS['st2']
S=['painting','mask']
T=S+['target_language']
def votes(split):
    a=pd.read_csv('tables/multilingual/dataset_eligible_group_votes.csv')
    return a[a.split==split].copy()
def design(d,fit):
    src=d.drop_duplicates(S+['source_language']).copy()
    g=fit.groupby('language')[['k','n']].sum()
    prior=(g.k+3.5)/(g.n+5)
    src['r']=src.source_p_positive-src.source_language.map(prior).fillna(.67)
    src['ext']=src.source_p_positive.isin([0,1]).astype(float)
    ag=src.groupby(S).agg(mu=('r','mean'),sd=('r','std'),size_src=('r','size'),ext=('ext','mean'))
    rows=d.drop_duplicates(T).merge(ag.reset_index(),on=S,validate='many_to_one')
    assert d.groupby(T).p_positive.nunique().max()==1
    a=logit(rows.p_positive.clip(.01,.99))
    b=logit(rows.target_language.map(prior).fillna(.67))
    shift=a-b
    mean=shift.groupby([rows.painting,rows['mask']]).transform('mean')
    agree=((.2-rows.sd.fillna(.2))/.2).clip(-1,1)
    support=((rows.size_src-5)/4).clip(-1,1)
    contrast=shift-mean
    x=pd.DataFrame(dict(offset=np.ones(len(rows)),scale=a,prior=b-.8,contrast=contrast,center=a*np.exp(-a*a),tail=np.tanh(a)*np.maximum(abs(a)-1.5,0),agree=agree*shift,support=support*shift,dispersion=agree,count=support,extreme=(rows.ext-.4)*shift,surprise=5*rows.mu-mean,differential=contrast*agree))
    x.index=pd.MultiIndex.from_frame(rows[T])
    return x.loc[pd.MultiIndex.from_frame(d[T])].reset_index(drop=True)
def prepare():
    g=votes('train')
    parts=[]
    for f in range(3):
        d=pd.read_csv(folder/f'fold-{f}.csv.gz')
        assert set(d.fold)=={f}
        d=d.merge(g[['painting','language','p_positive']].rename(columns={'language':'source_language','p_positive':'source_p_positive'}),validate='many_to_one')
        d=d.merge(g[['painting','language','k','n']].rename(columns={'language':'target_language'}),validate='many_to_one')
        pair=d.groupby(['source_language','target_language']).painting.transform('size')
        d['w']=1/pair/d.groupby('target_language').source_language.transform('nunique')/d.target_language.nunique()
        x=design(d,g[~g.painting.isin(d.painting)])
        parts.append(pd.concat([d,x.add_prefix('f_')],axis=1))
    df=pd.concat(parts,ignore_index=True)
    assert len(df)==176920 and df.groupby('painting').fold.nunique().max()==1
    return df
def features(x,lang,family):
    z=x[['offset','scale']].values
    if family=='platt':return z
    if family=='language':return np.column_stack([z,lang,lang*z[:,1:]])
    if family=='panel':return x.values
    return np.column_stack([x.values,lang,lang*z[:,1:]])
def learn(X,a,y,w,reg):
    w=w/w.sum()
    def fun(c):
        u=a+X@c
        return w@(np.logaddexp(0,u)-y*u)+reg*(c@c)/2,X.T@(w*(expit(u)-y))+reg*c
    opt=minimize(fun,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',tol=1e-10)
    assert opt.success
    return opt.x
def run():
    d=prepare()
    x=d.filter(regex='^f_').rename(columns=lambda k:k[2:])
    langs=pd.get_dummies(d.target_language,dtype=float)
    a=logit(d.p_positive.to_numpy().clip(.01,.99))
    y=(d.k/d.n).values
    f=d.fold.values
    w=d.w.values
    def score(z):
        p=expit(z).clip(.01,.99)
        return np.bincount(f,weights=-w*(y*np.log2(p)+(1-y)*np.log2(1-p)))
    base=score(a)
    assert abs(base.mean()-.6466139974736252)<1e-10
    rows=[]
    def record(name,c,z):
        delta=score(z)-base
        rows.append([name,c,*delta,delta.mean(),delta.max(),base.mean()+delta.mean()])
    record('identity',0,a)
    for name in x:
        for c in [-.2,-.1,-.05,.05,.1,.2]:
            record(name,c,a+c*x[name].values)
    # Collapse repeated source rows to one weighted target.
    idx=~d.duplicated(T).values
    weights=d.groupby(T).w.transform('sum').values
    for name in ['platt','panel','language','joint']:
        X=features(x,langs.values,name)
        for reg in [.001,.01,.1,1]:
            zz=a.copy()
            for j in range(3):
                tr=idx&(f!=j)
                coef=learn(X[tr],a[tr],y[tr],weights[tr],reg)
                zz[f==j]+=X[f==j]@coef
            record(name,reg,zz)
    tab=pd.DataFrame(rows,columns=['rule','parameter','delta0','delta1','delta2','mean_delta','worst_delta','loss']).sort_values('loss')
    tab.to_csv(dest/'cv.csv',index=False)
    print(base,tab.head(6).to_string(index=False))
    best=tab[tab.worst_delta<=0].iloc[0]
    spec=dict(rule=best.rule,c=best.parameter,loss=best.loss)
    if best.rule in ['platt','panel','language','joint']:
        X=features(x,langs.values,best.rule)
        spec['languages']=list(langs.columns)
        spec['coef']=learn(X[idx],a[idx],y[idx],weights[idx],best.parameter).tolist()
    (dest/'locked.json').write_text(json.dumps(spec,indent=2))
    print(best)
if __name__=='__main__' and sys.argv[1]=='cv':run()
path=dest/'ST2_Dot_OOF.zip'
def predict():
    spec=json.loads((dest/'locked.json').read_text())
    phase=load_phase('.','st2')
    validate_zip('base69175.zip','st2',phase)
    d=phase.merge(pd.read_csv('base69175.zip'),validate='one_to_one').assign(mask=0)
    g=votes('train')
    assert not set(d.painting)&set(g.painting)
    x=design(d,g)
    a=logit(d.p_positive.clip(.01,.99).values)
    if 'coef' in spec:
        langs=pd.get_dummies(d.target_language,dtype=float).reindex(columns=spec['languages'],fill_value=0)
        a+=features(x,langs.values,spec['rule'])@np.array(spec['coef'])
    elif spec['rule']!='identity':
        a+=spec['c']*x[spec['rule']].values
    rows=d[K].assign(p_positive=expit(a).clip(.01,.99))
    write_submission(path,'st2',phase,{'predictions.csv':rows})
    validate_zip(path,'st2',phase)
    print(len(rows),hashlib.sha256(path.read_bytes()).hexdigest())
def evaluate():
    v=load_phase('.','st2').merge(pd.read_csv(path),validate='one_to_one').merge(votes('val')[['painting','language','k','n']].rename(columns={'language':'target_language'}),validate='many_to_one')
    assert len(v)==2320
    stats=st2_scores(v)
    stats.pop('by_target').to_csv(dest/'languages.csv')
    print(stats)
    (dest/'dev.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='predict':predict()
    if sys.argv[1]=='evaluate':evaluate()
