"""Binomial two-factor latent painting model with fixed Gauss-Hermite quadrature over revealed votes."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logsumexp,logit
from scipy.optimize import minimize
from numpy.polynomial.hermite import hermgauss
from sklearn.decomposition import PCA
from dot_cv import K,S,T,prepare,votes,design,load_phase,st2_scores,validate_zip,write_submission
from refine import adjust

DIM=2
NODES=9
BLEND=.2
# Penalties are on total log likelihood, not a per-row average.
LAMBDA=30.
LAMBDA_VIS=120.
h,w=hermgauss(NODES)
nodes=np.stack(np.meshgrid(h,h),axis=-1).reshape(-1,DIM)*np.sqrt(2)
logweights=np.log(np.outer(w,w).ravel()/np.pi)

def anchor(x):
    return expit(adjust(x.scale.to_numpy(),.5,1,.5)+.2*np.tanh(x.surprise.to_numpy())*x.prior.to_numpy()).clip(.01,.99)

def collapse(d):
    d=d.copy()
    if 'w' in d:
        d['w']=d.groupby(T).w.transform('sum')
    return d.drop_duplicates(T).reset_index(drop=True)

def bank(path):
    with np.load(path,allow_pickle=False) as a:
        return pd.Index(a['paintings']),a['x'].astype(float)

def fit(g,visual,bank_data):
    paintings=pd.Index(sorted(g.painting.unique()))
    langs=pd.Index(sorted(g.language.unique()))
    N=g.pivot(index='painting',columns='language',values='n').reindex(index=paintings,columns=langs).fillna(0).to_numpy(float)
    C=g.pivot(index='painting',columns='language',values='k').reindex(index=paintings,columns=langs).fillna(0).to_numpy(float)
    n_l=N.sum(0)
    b0=logit((C.sum(0)+7)/(n_l+10))
    # Visual PCA trained only on fitting paintings; global and language-specific slopes.
    ix,raw=bank_data
    if visual:
        idx=ix.get_indexer(paintings)
        assert (idx>=0).all()
        pca=PCA(n_components=16,whiten=True,svd_solver='randomized',random_state=24).fit(raw[idx])
        def features(ids):
            i=ix.get_indexer(ids)
            assert (i>=0).all()
            return pca.transform(raw[i]).clip(-5,5)
    else:
        def features(ids):
            return np.empty((len(ids),0))
    X=features(paintings)
    m,l=N.shape
    q=len(nodes)
    f=X.shape[1]
    L0=np.tile([.9,0.],(l,1))
    # Break symmetry deterministically for the second factor.
    L0[:,1]=np.random.default_rng(24).normal(0,.12,l)
    start=np.concatenate([b0,L0.ravel(),np.zeros(f),np.zeros(f*l)])
    def unpack(v):
        return v[:l],v[l:l+l*DIM].reshape(l,DIM),v[l+l*DIM:l+l*DIM+f],v[l+l*DIM+f:].reshape(f,l)
    def fun(v):
        b,A,U,B=unpack(v)
        mu=b+(X@U)[:,None]+X@B
        z=mu[:,None,:]+(nodes@A.T)[None,:,:]
        logp=(z*C[:,None,:]-np.logaddexp(0,z)*N[:,None,:]).sum(2)+logweights
        marg=logsumexp(logp,axis=1)
        post=np.exp(logp-marg[:,None])
        err=post[:,:,None]*(C[:,None,:]-N[:,None,:]*expit(z))
        grad=err.sum(1)
        # shrink language effects and covariances; global visual slopes less penalized.
        center=A.mean(0)
        d=A-center
        reg=.5*LAMBDA*((b-b0)@(b-b0)+(d*d).sum()+center@center)
        reg+=.5*LAMBDA_VIS*((B*B).sum()+.25*(U@U))
        da=err.sum(0).T@nodes
        db=grad.sum(0)-LAMBDA*(b-b0)
        da-=LAMBDA*(d+center/l)
        du=X.T@grad.sum(1)-.25*LAMBDA_VIS*U
        dB=X.T@grad-LAMBDA_VIS*B
        return -marg.sum()+reg,-np.concatenate([db,da.ravel(),du,dB.ravel()])
    opt=minimize(fun,start,jac=True,method='L-BFGS-B',options={'maxiter':140,'ftol':1e-8,'gtol':1e-4})
    assert np.isfinite(opt.fun) and np.isfinite(opt.x).all()
    b,A,U,B=unpack(opt.x)
    approx_n=g.groupby('language').n.median().reindex(langs).to_numpy()
    def predict(rows):
        src=rows.drop_duplicates(S+['source_language'])
        panel=src.pivot(index=S,columns='source_language',values='source_p_positive').reindex(columns=langs)
        rows=collapse(rows)
        P=panel.to_numpy()
        known=np.isfinite(P)
        assert known.any(1).all()
        NN=known*approx_n[None,:]
        # No held-out source counts are available at prediction time.
        CC=np.nan_to_num(P)*NN
        V=features(panel.index.get_level_values('painting'))
        mu=b+(V@U)[:,None]+V@B
        z=mu[:,None,:]+(nodes@A.T)[None,:,:]
        logp=(z*CC[:,None,:]-np.logaddexp(0,z)*NN[:,None,:]).sum(2)+logweights
        post=np.exp(logp-logsumexp(logp,axis=1)[:,None])
        pred=(post[:,:,None]*expit(z)).sum(1)
        loc=panel.index.get_indexer(pd.MultiIndex.from_frame(rows[S]))
        j=langs.get_indexer(rows.target_language)
        assert (loc>=0).all()
        # Rare language fallback to shared fitted intercept/polarity if unseen in fitting paintings.
        p=(post*expit(b.mean()+nodes@A.mean(0)).ravel()[None,:]).sum(1)
        out=np.where(j>=0,pred[loc,np.maximum(j,0)],p[loc])
        return out.clip(.01,.99)
    return predict,{'converged':bool(opt.success),'iterations':int(opt.nit),'objective':float(opt.fun)}

def loss(rows,p):
    y=(rows.k/rows.n).to_numpy()
    return float(rows.w.to_numpy()@(-y*np.log2(p)-(1-y)*np.log2(1-p)))

def predict_models(g,te,B):
    te=te.copy()
    assert set(g.painting).isdisjoint(te.painting)
    p,info=fit(g,False,B)
    q,j=fit(g,True,B)
    return collapse(te),p(te),q(te),info,j

def main(args):
    B=bank(args.bank)
    d=prepare()
    g=votes('train')
    stats=[]
    for fold in sorted(d.fold.unique()):
        rows=d.loc[d.fold.eq(fold)]
        ref_rows,p,q,info,j=predict_models(g.loc[~g.painting.isin(rows.painting)],rows,B)
        ref=anchor(ref_rows.filter(regex='^f_').rename(columns=lambda x:x[2:]))
        v=loss(ref_rows,ref)
        stats.append({'fold':int(fold),'anchor':v,'latent':loss(ref_rows,p),'visual_latent':loss(ref_rows,q),
                 'latent_blend_delta':loss(ref_rows,(1-BLEND)*ref+BLEND*p)-v,
                 'visual_blend_delta':loss(ref_rows,(1-BLEND)*ref+BLEND*q)-v,
                 'panel_fit':info,'visual_fit':j})
        print(stats[-1],flush=True,file=__import__('sys').stderr)
    np.testing.assert_allclose(np.mean([v['anchor'] for v in stats]),.6456085250591584,atol=1e-10,rtol=0)
    passed=all(v['visual_fit']['converged'] and v['visual_blend_delta']<0 for v in stats)
    result={'folds':stats,'blend':BLEND,'rank':DIM,'quadrature_nodes_per_factor':NODES,'passed':passed}
    if args.development and passed:
        phase=load_phase('.','st2')
        validate_zip('base69175.zip','st2',phase)
        query=phase.merge(pd.read_csv('base69175.zip'),on=K,validate='one_to_one').assign(mask=0)
        rows,_,q,_,info=predict_models(g,query,B)
        assert info['converged']
        ref=anchor(design(query,g))
        ref=collapse(query.assign(ref=ref)).ref.to_numpy()
        pred=query[K+['mask']].merge(rows[T].assign(p_positive=(1-BLEND)*ref+BLEND*q),on=T,validate='many_to_one').drop(columns='mask')
        assert len(pred)==2320
        gold=votes('val')[['painting','language','k','n']].rename(columns={'language':'target_language'})
        score=st2_scores(phase.merge(pred,on=K,validate='one_to_one').merge(gold,validate='many_to_one'))
        result['development']={k:float(v) for k,v in score.items() if np.isscalar(v)}
        write_submission('ST2_Latent_Votes.zip','st2',phase,{'predictions.csv':pred})
        validate_zip('ST2_Latent_Votes.zip','st2',phase)
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',required=True)
    p.add_argument('--development',action='store_true')
    main(p.parse_args())
