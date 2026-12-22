"""Train-only comparison of binary and eight-emotion masked OpenCLIP heads."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp, softmax
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from dot_cv import K,S,T,prepare,votes,load_phase,validate_zip,write_submission,st2_scores,design
from refine import adjust

EMOTIONS=['amusement','awe','contentment','excitement','anger','disgust','fear','sadness']
REG=.04
BLEND=.15

def get_counts(path):
    a=pd.read_csv(path,usecols=['split','painting','language','emotion'])
    a=a[a.split.eq('train')&a.emotion.isin(EMOTIONS)]
    return a.groupby(['painting','language']).emotion.value_counts().unstack(fill_value=0).reindex(columns=EMOTIONS,fill_value=0)

def get_bank(path):
    with np.load(path,allow_pickle=False) as a:
        return pd.Index(a['paintings']),a['x'].astype(float)

def anchor(x):
    return expit(adjust(x.scale.to_numpy(),.5,1,.5)+.2*np.tanh(x.surprise.to_numpy())*x.prior.to_numpy()).clip(.01,.99)

def collapse(d):
    d=d.copy()
    if 'w' in d:
        d['w']=d.groupby(T).w.transform('sum')
    return d.drop_duplicates(T).reset_index(drop=True)

def features(d,train,bank,counts):
    # Fit all visual transforms and language priors on training paintings only.
    ix,raw=bank
    pca=PCA(n_components=48,whiten=True,random_state=14,svd_solver='randomized')
    ids=ix.get_indexer(train.painting.unique())
    assert (ids>=0).all()
    pca.fit(raw[ids])
    C=counts.loc[counts.index.get_level_values('painting').isin(train.painting)]
    pri=C.groupby('language').sum()
    globalprior=(pri.sum(0)+1)/(pri.to_numpy().sum()+8)
    prior=(pri+20*globalprior).div(pri.sum(1)+20,axis=0)
    langs=prior.index
    posprior=prior[EMOTIONS[:4]].sum(1)
    # Separate source mask and revealed value channels.
    def make(rows):
        c=collapse(rows)
        ps=rows.drop_duplicates(S+['source_language'])
        panel=ps.pivot(index=S,columns='source_language',values='source_p_positive').reindex(columns=langs)
        u=panel.sub(posprior,axis=1)
        p=u.reindex(pd.MultiIndex.from_frame(c[S])).to_numpy()
        seen=np.isfinite(p)
        r=np.nan_to_num(p)*2
        mean=r.sum(1)/np.maximum(seen.sum(1),1)
        langidx=langs.get_indexer(c.target_language)
        assert (langidx>=0).all()
        l=np.eye(len(langs))[langidx]
        im=ix.get_indexer(c.painting)
        assert (im>=0).all()
        x=pca.transform(raw[im]).clip(-5,5)
        # Conditional vision: target identity and revealed-panel average.
        cross=(l[:,:,None]*x[:,None,:12]).reshape(len(c),-1)
        F=np.column_stack([r,seen*.5,mean,seen.sum(1)*.08,l*2,x*.5,cross*.35,x[:,:12]*mean[:,None]])
        prob=prior.loc[c.target_language].to_numpy()
        return c,F,prob
    return make

def model(F,y,prior,w):
    w=w/w.sum()
    b=np.log(prior)
    dim=(F.shape[1],y.shape[1])
    def objective(a):
        A=a.reshape(dim)
        z=b+F@A
        p=softmax(z,axis=1)
        return w@(logsumexp(z,axis=1)-(y*z).sum(1))+REG*(A*A).sum()/2, (F.T@(w[:,None]*(p-y))+REG*A).ravel()
    opt=minimize(objective,np.zeros(np.prod(dim)),jac=True,method='L-BFGS-B',options={'maxiter':160,'ftol':1e-10})
    assert opt.success,opt.message
    return opt.x.reshape(dim)

def predict(fit,query,bank,counts):
    assert set(fit.painting).isdisjoint(query.painting)
    build=features(fit,fit,bank,counts)
    tr,F,pri=build(fit)
    te,X,P=build(query)
    c=counts.loc[pd.MultiIndex.from_frame(tr[['painting','target_language']]).set_names(['painting','language'])].to_numpy(float)
    n=c.sum(1)
    assert np.array_equal(n,tr.n) and np.array_equal(c[:,:4].sum(1),tr.k)
    Y=c/n[:,None]
    w=tr.w.to_numpy()
    # Matching features and regularization, only the class supervision differs.
    A=model(F,Y,pri,w)
    q=softmax(np.log(P)+X@A,axis=1)[:,:4].sum(1)
    Y2=np.column_stack([Y[:,:4].sum(1),Y[:,4:].sum(1)])
    pri2=np.column_stack([pri[:,:4].sum(1),pri[:,4:].sum(1)])
    P2=np.column_stack([P[:,:4].sum(1),P[:,4:].sum(1)])
    B=model(F,Y2,pri2,w)
    b=softmax(np.log(P2)+X@B,axis=1)[:,0]
    return te,q.clip(.01,.99),b.clip(.01,.99)

def loss(d,p):
    y=(d.k/d.n).to_numpy()
    return float(d.w.to_numpy()@(-y*np.log2(p)-(1-y)*np.log2(1-p)))

def main(args):
    counts=get_counts(args.annotations)
    bank=get_bank(args.bank)
    d=prepare()
    scores=[]
    for f in sorted(d.fold.unique()):
        te,q,b=predict(d[d.fold.ne(f)],d[d.fold.eq(f)],bank,counts)
        p=anchor(te.filter(regex='^f_').rename(columns=lambda k:k[2:]))
        ref=loss(te,p)
        scores.append({'fold':int(f),'reference':ref,'binary':loss(te,b),'eight':loss(te,q),
                      'binary_blend_delta':loss(te,(1-BLEND)*p+BLEND*b)-ref,
                      'eight_blend_delta':loss(te,(1-BLEND)*p+BLEND*q)-ref})
    np.testing.assert_allclose(np.mean([r['reference'] for r in scores]),.6456085250591584,rtol=0,atol=1e-10)
    passed=all(r['eight_blend_delta']<0 for r in scores)
    result={'folds':scores,'blend':BLEND,'ridge':REG,'passed':passed}
    if passed and args.development:
        phase=load_phase('.','st2')
        validate_zip('base69175.zip','st2',phase)
        query=phase.merge(pd.read_csv('base69175.zip'),on=K,validate='one_to_one').assign(mask=0)
        te,q,_=predict(d,query,bank,counts)
        p=anchor(design(query,votes('train')))
        p=collapse(query.assign(p=p)).p.to_numpy()
        pred=query[K+['mask']].merge(te[T].assign(p_positive=(1-BLEND)*p+BLEND*q),on=T,validate='many_to_one').drop(columns='mask')
        assert len(pred)==2320
        gold=votes('val')[['painting','language','k','n']].rename(columns={'language':'target_language'})
        scored=phase.merge(pred,on=K,validate='one_to_one').merge(gold,validate='many_to_one')
        result['development']={k:float(v) for k,v in st2_scores(scored).items() if np.isscalar(v)}
        write_submission('ST2_Emotion_Multitask.zip','st2',phase,{'predictions.csv':pred})
        validate_zip('ST2_Emotion_Multitask.zip','st2',phase)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',required=True)
    p.add_argument('--annotations',required=True)
    p.add_argument('--development',action='store_true')
    main(p.parse_args())
