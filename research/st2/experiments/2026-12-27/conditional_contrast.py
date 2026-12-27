"""Conditional pair likelihood for language contrasts, no held-out target labels."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from dot_cv import prepare,votes,T,S,K,load_phase,validate_zip,write_submission,design,st2_scores
from refine import adjust

BANK=Path('../results/st2-visual-ablation/openclip_embeddings.npz')
OUT=Path('conditional_contrast')
BLEND=.20

def incumbent(d):
    x=d.filter(regex='^f_').rename(columns=lambda k:k[2:])
    return expit(adjust(x.scale.to_numpy(),.5,1,.5)+.2*np.tanh(x.surprise.to_numpy())*x.prior.to_numpy()).clip(.01,.99)

def features(names, query):
    bank=np.load(BANK,allow_pickle=False)
    index={p:i for i,p in enumerate(bank['paintings'])}
    assert (set(names)|set(query))<=set(index)
    a=[index[p] for p in names]; b=[index[p] for p in query]
    x=bank['x'].astype(float)
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    pca=PCA(n_components=12,svd_solver='full',whiten=True)
    z=pca.fit_transform(x[a]); q=pca.transform(x[b])
    s=bank['semantic'].astype(float)
    mu=s[a].mean(0); sd=s[a].std(0).clip(1e-6)
    return np.column_stack([np.ones(len(a)),z,(s[a]-mu)/sd]),np.column_stack([np.ones(len(b)),q,(s[b]-mu)/sd])

def fit_contrasts(X,R):
    # R: proportions with NaN for missing language observations.
    # Given a discordant Bernoulli pair on one painting,
    # P(language i positive, language j negative | discordance)
    # is logistic(a_i-a_j); the painting intercept cancels.
    n,L=R.shape; F=X.shape[1]
    avail=np.isfinite(R)
    r=np.nan_to_num(R)
    positive=r[:,:,None]*(1-r[:,None,:])
    mask=avail[:,:,None]&avail[:,None,:]&(~np.eye(L,dtype=bool)[None,:,:])
    y=np.where(mask,positive,0.)
    total=y+y.transpose(0,2,1)
    # Equal total possible pair weight per painting, retaining relative
    # discordance probability instead of dividing by discordance itself.
    weight=1/np.maximum(1,mask.sum((1,2)))/n
    y*=weight[:,None,None]; total*=weight[:,None,None]
    ridge=np.full((F,L),.015)
    ridge[0,:]=.001
    def objective(v):
        B=v.reshape(F,L)
        score=X@B
        delta=score[:,:,None]-score[:,None,:]
        loss=(total*np.logaddexp(0,delta)-y*delta).sum()+.5*np.sum(ridge*B**2)
        res=total*expit(delta)-y
        grad=X.T@(res.sum(2)-res.sum(1))+ridge*B
        return loss,grad.ravel()
    zero=np.zeros(F*L)
    # Check the analytic directional derivative before fitting.
    direction=np.random.default_rng(17).normal(size=zero.size)
    direction/=np.linalg.norm(direction)
    h=1e-5
    fd=(objective(zero+h*direction)[0]-objective(zero-h*direction)[0])/(2*h)
    assert abs(fd-objective(zero)[1]@direction)<1e-7
    opt=minimize(objective,zero,jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-12,'gtol':1e-7})
    assert opt.success,opt.message
    return opt.x.reshape(F,L),int(opt.nit)

def predict_fold(d,fit):
    names=np.sort(fit.painting.unique()); query=np.sort(d.painting.unique())
    assert not set(names)&set(query)
    langs=np.sort(fit.language.unique())
    assert set(d.target_language)<=set(langs) and set(d.source_language)<=set(langs)
    R=fit.pivot(index='painting',columns='language',values='p_positive').reindex(index=names,columns=langs).values
    X,Q=features(names,query)
    counts=fit.groupby('language').n.median().reindex(langs).to_numpy()
    # Estimate common intercept prior from fitting groups only, using
    # one equal-weight Bernoulli observation per group.
    pooled=np.nanmean(R)
    li={l:i for i,l in enumerate(langs)}; pi={p:i for i,p in enumerate(query)}
    rows=d.drop_duplicates(T).reset_index(drop=True)
    sources=d.drop_duplicates(S+['source_language']).groupby(S,sort=False)
    pred={}; iterations={}
    for mode,xx,qq in [('language',X[:,:1],Q[:,:1]),('visual',X,Q)]:
        B,it=fit_contrasts(xx,R); iterations[mode]=it
        scores=qq@B
        result=np.zeros(len(rows))
        for key,ix in rows.groupby(S,sort=False).indices.items():
            src=sources.get_group(key)
            js=[li[l] for l in src.source_language]
            a=scores[pi[key[0]]]
            n=counts[js]; y=src.source_p_positive.to_numpy()
            # Recover common painting logit from revealed sources. Two
            # pooled-prior pseudo-votes prevent separation at all-0/all-1.
            intercept=logit(pooled)
            for _ in range(20):
                p=expit(intercept+a[js]); p0=expit(intercept)
                grad=np.dot(n,p-y)+2*(p0-pooled)
                hess=np.dot(n,p*(1-p))+2*p0*(1-p0)
                step=np.clip(grad/max(hess,1e-9),-2,2)
                intercept-=step
                if abs(step)<1e-9:break
            result[ix]=expit(intercept+a[[li[l] for l in rows.target_language.iloc[ix]]])
        pred[mode]=result.clip(.01,.99)
    return rows,pred,iterations

def cv():
    d=prepare(); g=votes('train'); report=[]
    for f in range(3):
        sub=d[d.fold==f].copy(); fit=g[~g.painting.isin(sub.painting)]
        sub['weight']=sub.groupby(T).w.transform('sum')
        rows,pred,its=predict_fold(sub,fit)
        p=incumbent(rows); y=(rows.k/rows.n).to_numpy(); w=rows.weight.to_numpy()
        def loss(q):
            q=q.clip(.01,.99)
            return float(-w@(y*np.log2(q)+(1-y)*np.log2(1-q)))
        base=loss(p)
        row={'fold':f,'paintings':int(rows.painting.nunique()),'reference':base,'iterations':its}
        for m,q in pred.items():
            b=loss((1-BLEND)*p+BLEND*q)
            row[m]={'standalone':loss(q),'blend':b,'delta':b-base}
        # Follow-up Train-only ablation: isolate the incremental visual
        # contrast rather than blend the weaker absolute prediction.
        q=expit(logit(p)+BLEND*(logit(pred['visual'])-logit(pred['language'])))
        b=loss(q)
        row['visual_offset']={'loss':b,'delta':b-base}
        print(row,flush=True); report.append(row)
    spec={'blend':BLEND,'folds':report,'reference_mean':float(np.mean([r['reference'] for r in report])),
          'promote_blend':all(r['visual']['delta']<0 and r['visual']['blend']<r['language']['blend'] for r in report),
          'promote_offset':all(r['visual_offset']['delta']<0 for r in report)}
    assert abs(spec['reference_mean']-.6456085250591584)<1e-10
    OUT.mkdir(exist_ok=True); (OUT/'train.json').write_text(json.dumps(spec,indent=2)+'\n')
    print(spec,flush=True)

def predict():
    spec=json.loads((OUT/'train.json').read_text())
    assert spec['promote_offset'] or spec['promote_blend']
    phase=load_phase('.','st2')
    d=phase.merge(pd.read_csv('base69175.zip'),validate='one_to_one').assign(mask=0)
    g=votes('train')
    d=pd.concat([d,design(d,g).add_prefix('f_')],axis=1)
    rows,pred,_=predict_fold(d,g)
    p=incumbent(rows)
    q=(expit(logit(p)+BLEND*(logit(pred['visual'])-logit(pred['language'])))
       if spec['promote_offset'] else (1-BLEND)*p+BLEND*pred['visual'])
    out=d[K+['mask']].merge(rows[T].assign(p_positive=q.clip(.01,.99)),on=T,validate='many_to_one')[K+['p_positive']]
    path=OUT/'ST2_Conditional_Contrast.zip'
    write_submission(path,'st2',phase,{'predictions.csv':out})
    validate_zip(path,'st2',phase)

def evaluate():
    phase=load_phase('.','st2'); path=OUT/'ST2_Conditional_Contrast.zip'
    validate_zip(path,'st2',phase)
    d=phase.merge(pd.read_csv(path),validate='one_to_one').merge(votes('val')[['painting','language','k','n']].rename(columns={'language':'target_language'}),validate='many_to_one')
    assert len(d)==2320 and d.painting.nunique()==83 and d.target_language.nunique()==21
    stats=st2_scores(d); stats.pop('by_target')
    (OUT/'dev.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)

if __name__=='__main__':
    {'cv':cv,'predict':predict,'evaluate':evaluate}[sys.argv[1]]()
