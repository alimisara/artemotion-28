"""Group-robust binomial calibration under revealed-panel composition shifts."""
import argparse,json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
from sklearn.decomposition import PCA
from dot_cv import K,S,T,prepare,votes,design,load_phase,st2_scores,validate_zip,write_submission
from refine import adjust

TAU=.005
RIDGE=.025
ROBUST_FRACTION=.5
# Fixed group definitions before examining candidate losses:
# small/medium/large panel crossed with rare/common target.
PANEL_CUTS=(3,5)
TARGET_CUT=500

def bank_load(path):
    with np.load(path,allow_pickle=False) as a:
        return pd.Index(a['paintings']),a['x'].astype(float),a['semantic'].astype(float)

def collapse(d):
    d=d.copy()
    if 'w' in d:
        d['w']=d.groupby(T).w.transform('sum')
    return d.drop_duplicates(T).reset_index(drop=True)

def base(x):
    return adjust(x.scale.to_numpy(),.5,1,.5)+.2*np.tanh(x.surprise.to_numpy())*x.prior.to_numpy()

def builder(train,g,bank):
    assert set(train.painting).issubset(set(g.painting))
    counts=g.groupby('language').painting.nunique()
    gr=g.groupby('language')[['k','n']].sum()
    pri=(gr.k+3.5)/(gr.n+5)
    langs=pd.Index(sorted(train.target_language.unique()))
    ix,raw,sem=bank
    idx=ix.get_indexer(train.painting.unique())
    assert (idx>=0).all()
    pca=PCA(n_components=16,whiten=True,random_state=25,svd_solver='randomized').fit(raw[idx])
    sm=sem[idx].mean(0)
    ss=sem[idx].std(0).clip(.01,None)
    def transform(d,x):
        src=d.drop_duplicates(S+['source_language']).copy()
        src['res']=src.source_p_positive-src.source_language.map(pri).fillna(.67)
        src['scarce']=src.source_language.map(counts).fillna(0)<TARGET_CUT
        a=src.groupby(S).agg(n=('source_language','size'),scarcity=('scarce','mean'),mu=('res','mean'),sd=('res','std'))
        f=collapse(pd.concat([d.reset_index(drop=True),x.add_prefix('feat_').reset_index(drop=True)],axis=1))
        x=f.filter(regex='^feat_').rename(columns=lambda c:c[5:])
        A=a.reindex(pd.MultiIndex.from_frame(f[S]))
        n=A.n.to_numpy()
        rare=f.target_language.map(counts).fillna(0).to_numpy()<TARGET_CUT
        group=2*np.digitize(n,PANEL_CUTS,right=True)+rare.astype(int)
        panel=src.pivot(index=S,columns='source_language',values='res').reindex(columns=langs)
        R=panel.reindex(pd.MultiIndex.from_frame(f[S])).to_numpy()
        seen=np.isfinite(R)
        R=np.nan_to_num(R)
        l=langs.get_indexer(f.target_language)
        L=np.eye(len(langs))[np.maximum(l,0)]*(l>=0)[:,None]
        ii=ix.get_indexer(f.painting)
        assert (ii>=0).all()
        V=pca.transform(raw[ii]).clip(-4,4)
        C=((sem[ii]-sm)/ss).clip(-4,4)
        # Fixed, bounded channels. Interactions permit calibration to depend on
        # uncertainty, target language, source panel and visual composition.
        z=base(x)
        X=np.column_stack([x.to_numpy(),L*.5,np.tanh(z)[:,None]*L*.5,
           R,seen*.25,A.scarcity.to_numpy(),A.sd.fillna(0).to_numpy(),
           V*.25,C*.25,V*.15*np.tanh(z)[:,None]])
        return f,z,X,group
    return transform

def fit(X,z,y,w,group,robust):
    w=w/w.sum()
    old=np.logaddexp(0,z)-y*z
    ids=np.unique(group)
    G=np.column_stack([(group==i)*w for i in ids])
    mass=G.sum(0)
    G/=mass[None,:]
    # Smooth maximum of the excess loss over the existing forecast, not
    # absolute group loss (groups can have different irreducible uncertainty).
    def obj(b):
        t=z+X@b
        diff=np.logaddexp(0,t)-y*t-old
        g=G.T@diff
        v=w@diff
        d=expit(t)-y
        if robust:
            lam=ROBUST_FRACTION
            soft=np.exp(g/TAU-logsumexp(g/TAU))
            v=(1-lam)*v+lam*TAU*(logsumexp(g/TAU)-np.log(len(g)))
            weights=(1-lam)*w+lam*(G@soft)
        else:
            weights=w
        return v+.5*RIDGE*(b@b),X.T@(weights*d)+RIDGE*b
    opt=minimize(obj,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-11,'maxiter':150})
    assert opt.success,opt.message
    return opt.x

def fit_predict(train,test,g,B,xtrain,xtest):
    assert set(train.painting).isdisjoint(test.painting)
    assert set(g.painting).isdisjoint(test.painting)
    build=builder(train,g,B)
    tr,z,F,group=build(train,xtrain)
    te,a,Q,tgroup=build(test,xtest)
    y=(tr.k/tr.n).to_numpy()
    w=tr.w.to_numpy()
    out=[]
    for robust in [False,True]:
        b=fit(F,z,y,w,group,robust)
        out.append(expit(a+Q@b).clip(.01,.99))
    return te,expit(a).clip(.01,.99),out,tgroup

def losses(d,p):
    y=(d.k/d.n).to_numpy()
    return -y*np.log2(p)-(1-y)*np.log2(1-p)

def main(args):
    B=bank_load(args.bank)
    d=prepare()
    g=votes('train')
    x=d.filter(regex='^f_').rename(columns=lambda c:c[2:])
    stats=[]
    for fold in sorted(d.fold.unique()):
        val=d.fold.eq(fold)
        r,anchor,(nom,rob),groups=fit_predict(d.loc[~val],d.loc[val],g.loc[~g.painting.isin(d.loc[val,'painting'])],B,x.loc[~val],x.loc[val])
        w=r.w.to_numpy()
        l=losses(r,anchor)
        dy=losses(r,nom)-l
        dr=losses(r,rob)-l
        per=[]
        for j in np.unique(groups):
            ix=groups==j
            per.append({'group':int(j),'paintings':int(r.loc[ix,'painting'].nunique()),'weight':float(w[ix].sum()),
                        'nominal_delta':float(w[ix]@dy[ix]/w[ix].sum()),'robust_delta':float(w[ix]@dr[ix]/w[ix].sum())})
        stats.append({'fold':int(fold),'anchor':float(w@l),'nominal_delta':float(w@dy),'robust_delta':float(w@dr),
                      'subgroups':per,'worst_nominal':max(v['nominal_delta'] for v in per),
                      'worst_robust':max(v['robust_delta'] for v in per)})
    np.testing.assert_allclose(np.mean([f['anchor'] for f in stats]),.6456085250591584,atol=1e-10,rtol=0)
    # The robust objective must improve every fold and reduce worst
    # group excess relative to the equally regularized nominal control.
    passed=all(f['robust_delta']<0 and f['worst_robust']<=f['worst_nominal'] for f in stats)
    result={'folds':stats,'tau_nats':TAU,'ridge':RIDGE,'robust_fraction':ROBUST_FRACTION,'passed':passed}
    if passed and args.development:
        phase=load_phase('.','st2')
        validate_zip('base69175.zip','st2',phase)
        query=phase.merge(pd.read_csv('base69175.zip'),on=K,validate='one_to_one').assign(mask=0)
        rows,anchor,(_,rob),_=fit_predict(d,query,g,B,x,design(query,g))
        pred=query[K+['mask']].merge(rows[T].assign(p_positive=rob),on=T,validate='many_to_one').drop(columns='mask')
        assert len(pred)==2320
        gold=votes('val')[['painting','language','k','n']].rename(columns={'language':'target_language'})
        scored=phase.merge(pred,on=K,validate='one_to_one').merge(gold,validate='many_to_one')
        result['development']={k:float(v) for k,v in st2_scores(scored).items() if np.isscalar(v)}
        write_submission('ST2_Robust_Panel.zip','st2',phase,{'predictions.csv':pred})
        validate_zip('ST2_Robust_Panel.zip','st2',phase)
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',required=True)
    p.add_argument('--development',action='store_true')
    main(p.parse_args())
