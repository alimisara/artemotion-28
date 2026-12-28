"""Cross-fitted visual emotion bottleneck, comparing eligible and all Train votes."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from dot_cv import prepare,votes,T,S,K,load_phase,validate_zip,write_submission,design,st2_scores
from refine import adjust

OUT=Path('supervised_bottleneck')
BANK=Path('../results/st2-visual-ablation/openclip_embeddings.npz')
RAW=Path('annotations/artelingo28_train_val.csv')
EMO=['amusement','awe','contentment','excitement','anger','disgust','fear','sadness','something else','other']
BLEND=.20
RIDGE=.025

def raw_counts():
    a=pd.read_csv(RAW,usecols=['split','painting','language','emotion'])
    a=a[a.split.eq('train') & a.emotion.isin(EMO)]
    return a.groupby(['painting','language']).emotion.value_counts().unstack(fill_value=0).reindex(columns=EMO,fill_value=0)

def visual_bank():
    with np.load(BANK,allow_pickle=False) as b:
        x=b['x'].astype(float)
        return pd.Index(b['paintings']),x/np.linalg.norm(x,axis=1,keepdims=True)

def project(fit_names, query_names, counts, bank, mode):
    assert not set(fit_names)&set(query_names)
    C=counts.loc[counts.index.get_level_values('painting').isin(fit_names)]
    assert set(C.index.get_level_values('painting'))<=set(fit_names)
    if mode=='eligible':
        C=C[EMO[:8]]; C=C[C.sum(1)>=5]
    # Smooth group-level distribution; remove language-collection priors
    # before pooling by painting to avoid learning mere language presence.
    prior=(C.groupby('language').sum()+1)
    prior=prior.div(prior.sum(1),axis=0)
    P=prior.reindex(C.index.get_level_values('language')).to_numpy()
    R=(C.to_numpy()+2*P)/(C.sum(1).to_numpy()[:,None]+2)-P
    Y=pd.DataFrame(R,index=C.index).groupby('painting').mean()
    ix,x=bank
    ii=ix.get_indexer(Y.index); jj=ix.get_indexer(query_names)
    assert min(ii)>=0 and min(jj)>=0
    # Nonlinear kernel on normalized OpenCLIP image vectors. Multi-output
    # ridge uses a single factorization for the emotion-distribution channels.
    a=x[ii]; b=x[jj]
    H=np.exp(4*(a@a.T-1))
    H.flat[::len(H)+1]+=.8
    mu=Y.to_numpy().mean(0)
    return mu+np.exp(4*(b@a.T-1))@np.linalg.solve(H,Y.to_numpy()-mu)

def inner_features(names,query,counts,bank,mode):
    names=np.sort(names); query=np.sort(query)
    z=np.zeros((len(names),8 if mode=='eligible' else 10))
    for a,b in KFold(3,shuffle=True,random_state=28).split(names):
        z[b]=project(names[a],names[b],counts,bank,mode)
    q=project(names,query,counts,bank,mode)
    # Scaling learned only on cross-fitted fitting features.
    mu=z.mean(0); sd=z.std(0).clip(.01)
    return pd.DataFrame(((z-mu)/sd).clip(-4,4),index=names),pd.DataFrame(((q-mu)/sd).clip(-4,4),index=query)

def rows(d):
    d=d.copy()
    if 'w' in d: d['w']=d.groupby(T).w.transform('sum')
    return d.drop_duplicates(T).reset_index(drop=True)

def panel(d,g,langs):
    r=rows(d)
    pri=g.groupby('language')[['k','n']].sum()
    pri=(pri.k+3.5)/(pri.n+5)
    src=d.drop_duplicates(S+['source_language']).copy()
    src['r']=src.source_p_positive-src.source_language.map(pri)
    panel=src.pivot(index=S,columns='source_language',values='r').reindex(columns=langs)
    A=panel.reindex(pd.MultiIndex.from_frame(r[S])).to_numpy()
    seen=np.isfinite(A); A=np.nan_to_num(A)
    ct=seen.sum(1); mu=A.sum(1)/ct
    sd=np.sqrt(np.maximum((A*A).sum(1)/ct-mu*mu,0))
    L=np.eye(len(langs))[langs.get_indexer(r.target_language)]
    assert (langs.get_indexer(r.target_language)>=0).all()
    offset=logit(r.target_language.map(pri).to_numpy())+4*mu
    F=np.column_stack([np.ones(len(r)),L,A*2,seen*.4,mu*4,sd*4,ct*.15,L*mu[:,None]*4])
    return r,F,offset,L,mu

def augment(F,L,mu,table,r):
    Z=table.loc[r.painting].to_numpy()
    return np.column_stack([F,Z*.5,(L[:,:,None]*Z[:,None,:]).reshape(len(r),-1)*.4,Z*mu[:,None]*2])

def learn(F,r,offset):
    y=(r.k/r.n).to_numpy(); w=r.w.to_numpy(); w=w/w.sum()
    def fun(b):
        z=offset+F@b
        return w@(np.logaddexp(0,z)-y*z)+.5*RIDGE*(b@b),F.T@(w*(expit(z)-y))+RIDGE*b
    opt=minimize(fun,np.zeros(F.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':180,'ftol':1e-11})
    assert opt.success,opt.message
    return opt.x

def predict_fold(tr,te,g,counts,bank):
    names=tr.painting.unique(); query=te.painting.unique()
    assert not set(names)&set(query)
    g=g[g.painting.isin(names)]
    langs=pd.Index(sorted(g.language.unique()))
    r,F,o,L,m=panel(tr,g,langs)
    q,X,p,Q,n=panel(te,g,langs)
    pred={'panel':expit(p+X@learn(F,r,o))}
    for mode in ('eligible','all'):
        z,v=inner_features(names,query,counts,bank,mode)
        H=augment(F,L,m,z,r); J=augment(X,Q,n,v,q)
        pred[mode]=expit(p+J@learn(H,r,o))
    return q,{k:v.clip(.01,.99) for k,v in pred.items()}

def incumbent(r):
    x=r.filter(regex='^f_').rename(columns=lambda k:k[2:])
    return expit(adjust(x.scale.to_numpy(),.5,1,.5)+.2*np.tanh(x.surprise.to_numpy())*x.prior.to_numpy()).clip(.01,.99)

def score(r,p):
    y=(r.k/r.n).to_numpy(); p=p.clip(.01,.99)
    return float(-r.w.to_numpy()@(y*np.log2(p)+(1-y)*np.log2(1-p)))

def cv():
    d=prepare(); g=votes('train'); counts=raw_counts(); bank=visual_bank()
    report=[]
    for f in range(3):
        r,pred=predict_fold(d[d.fold.ne(f)],d[d.fold.eq(f)],g,counts,bank)
        p=incumbent(r); ref=score(r,p)
        row={'fold':f,'paintings':int(r.painting.nunique()),'reference':ref}
        for k,q in pred.items():
            b=score(r,(1-BLEND)*p+BLEND*q)
            row[k]={'standalone':score(r,q),'blend':b,'delta':b-ref}
        # Diagnostic: isolate learned visual information from weaker panel prediction.
        for k in ('eligible','all'):
            b=score(r,expit(logit(p)+BLEND*(logit(pred[k])-logit(pred['panel']))))
            row[k+'_offset']={'loss':b,'delta':b-ref}
        print(row,flush=True); report.append(row)
    spec={'blend':BLEND,'ridge':RIDGE,'folds':report,'reference_mean':float(np.mean([r['reference'] for r in report])),
          'promote':all(r['all']['delta']<0 and r['all']['blend']<min(r['panel']['blend'],r['eligible']['blend']) for r in report),
          'promote_offset':all(r['all_offset']['delta']<0 and r['all_offset']['loss']<r['eligible_offset']['loss'] for r in report)}
    assert abs(spec['reference_mean']-.6456085250591584)<1e-10
    (OUT/'train.json').write_text(json.dumps(spec,indent=2)+'\n')

def predict():
    spec=json.loads((OUT/'train.json').read_text())
    assert spec['promote'] or spec['promote_offset']
    d=prepare(); g=votes('train'); phase=load_phase('.','st2')
    te=phase.merge(pd.read_csv('base69175.zip'),validate='one_to_one').assign(mask=0)
    te=pd.concat([te,design(te,g).add_prefix('f_')],axis=1)
    r,pred=predict_fold(d,te,g,raw_counts(),visual_bank())
    p=incumbent(r)
    q=expit(logit(p)+BLEND*(logit(pred['all'])-logit(pred['panel']))) if spec['promote_offset'] else (1-BLEND)*p+BLEND*pred['all']
    out=te[K+['mask']].merge(r[T].assign(p_positive=q),on=T,validate='many_to_one')[K+['p_positive']]
    path=OUT/'ST2_Bottleneck.zip'
    write_submission(path,'st2',phase,{'predictions.csv':out}); validate_zip(path,'st2',phase)

def evaluate():
    phase=load_phase('.','st2'); path=OUT/'ST2_Bottleneck.zip'
    validate_zip(path,'st2',phase)
    d=phase.merge(pd.read_csv(path),validate='one_to_one').merge(votes('val')[['painting','language','k','n']].rename(columns={'language':'target_language'}),validate='many_to_one')
    assert len(d)==2320 and d.painting.nunique()==83 and d.target_language.nunique()==21
    stats=st2_scores(d); stats.pop('by_target')
    (OUT/'dev.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)

if __name__=='__main__':
    {'cv':cv,'predict':predict,'evaluate':evaluate}[sys.argv[1]]()
