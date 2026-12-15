"""Does the successful ST3 low-count Train signal improve ST2 through visible-panel recalibration?"""
import json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.decomposition import PCA
from scipy.optimize import minimize
from scipy.special import expit
from st2_continuous_posterior import tr,dev,allg,items,xi,lang,il,folds,subset,ci,score,lg,anchor,oof
from research.st2.model import SCENARIO,TARGET,simulate
from research.data import KEYS
K=KEYS['st2']; OUT=Path('art_20261215/st2'); L=len(lang)
ann=pd.read_csv('repo/annotations/artelingo28_train_val.csv',usecols=['split','painting','language','emotion'])
ann=ann.loc[ann.split.eq('train')&ann.emotion.isin({'anger','disgust','fear','sadness','amusement','awe','contentment','excitement'})].copy()
ann['pos']=ann.emotion.isin({'amusement','awe','contentment','excitement'})
ann=ann.groupby(['painting','language']).pos.agg(k='sum',n='size').reset_index()
assert set(ann.painting).isdisjoint(dev.targets.painting)
banks=[]
for fn in ('siglip2_frozen_features.npz','openclip_frozen_features.npz','dinov2_280_st2_features.npz','dinov2_base_st2_features.npz'):
    z=np.load(fn,allow_pickle=False)
    y=pd.DataFrame(z['features'],index=z['paintings']).reindex(items).to_numpy(float)
    ok=np.isfinite(y).all(1)
    banks.append((np.nan_to_num(y),ok))
def prepare(J):
    parts=[]
    for U,mask in banks:
        P=PCA(n_components=24,whiten=True,svd_solver='randomized',random_state=711)
        P.fit(U[J[mask[J]]]); enc=np.zeros((len(U),24)); enc[mask]=P.transform(U[mask]).clip(-4,4)
        parts.append(enc)
    return np.column_stack(parts)
def model(X,p,n,weak):
    if weak:
        adj=np.where(n>=5,1.,.7)
        size=(adj*n).sum(0)+20.
        adj=adj*np.minimum(2.,(size.max()/size)**.35)
    else: adj=(n>=5).astype(float)
    S=(adj*n).sum(); NN=adj*n; PP=adj*p; D=X.shape[1]
    def calc(w):
        b=w[:L]; v=w[L:L+D]; B=w[L+D:].reshape(D,L)
        x=b+(X@v)[:,None]+X@B
        e=(expit(x)*NN-PP)/S
        penalty=np.r_[np.full(L,.002),np.full(D,.20),np.full(D*L,.40)]
        cost=(np.logaddexp(0,x)*NN-x*PP).sum()/S+.5*(penalty*w*w).sum()
        return cost,np.r_[e.sum(0),X.T@e.sum(1),(X.T@e).ravel()]+penalty*w
    z0=np.r_[lg((PP.sum(0)+1)/(NN.sum(0)+2)),np.zeros(D*(1+L))]
    fit=minimize(calc,z0,jac=True,method='L-BFGS-B',options={'maxiter':170,'ftol':1e-9,'gtol':2e-7})
    assert fit.success,(fit.message,weak)
    w=fit.x
    return lambda v:w[:L]+(v@w[L:L+D])[:,None]+v@w[L+D:].reshape(D,L)
def run(fit,s,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    ar=ann.loc[ann.painting.isin(fit.painting)]
    ps=ar.pivot(index='painting',columns='language',values='k').reindex(columns=lang).fillna(0.)
    ns=ar.pivot(index='painting',columns='language',values='n').reindex(index=ps.index,columns=lang).fillna(0.)
    ids=np.array([xi[i] for i in ps.index]); x=prepare(ids)
    counts,total=ps.to_numpy(),ns.to_numpy()
    v=s.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    observed=v.to_numpy(); m=np.isfinite(observed); observed=np.nan_to_num(observed)
    j=np.array([xi[p] for p,z in v.index]);q=s.targets[TARGET].copy()
    row=v.index.get_indexer(pd.MultiIndex.from_frame(q[SCENARIO])); l=q.target_language.map(il).to_numpy()
    assert (row>=0).all() and not m[row,l].any()
    for weak in (False,True):
        y=model(x[ids],counts,total,weak)(x[j])
        contrast=y[row,l]-((y*m).sum(1)/m.sum(1))[row]
        q[f'center|{weak}']=contrast
        for r in (.4,.9):
            D=np.zeros(len(y))
            for t in range(12):
                p=expit(y+D[:,None])
                D-=np.clip((((p-observed)*m).sum(1)+r*D)/((p*(1-p)*m).sum(1)+r),-.8,.8)
            q[f'posterior|{weak}|{r}']=y[row,l]+D[row]
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    ret=t.merge(q,on=TARGET,validate='many_to_one')
    if f is None:
        g=allg.query("split=='val'").rename(columns={'language':'target_language'})
        ret=ret.merge(g[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one').merge(anchor,on=K,validate='one_to_one')
        assert len(ret)==2320 and ret.painting.nunique()==83
    else:
        ref=oof.loc[oof.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        ret=ret.merge(ref,on=K+['mask'],validate='one_to_one')
    assert len(ret)==len(t)
    return ret
def variants(d):
    x=lg(d.anchor);res={'anchor':d.anchor}
    for w in (.12,.28,.45):
        res[f'contrast|{w}']=expit(x+w*(d['center|True']-d['center|False']))
        for r in (.4,.9):
            v=d[f'posterior|True|{r}']; b=d[f'posterior|False|{r}']
            res[f'offset|{r}|{w}']=expit(x+w*(v-b))
            res[f'blend|{r}|{w}']=expit((1-w)*x+w*v)
    return res
if __name__=='__main__':
    sc=simulate(tr,4,815); cv=[]
    for f,b in folds.groupby('fold'):
        h=set(b.painting)
        d=run(tr.loc[~tr.painting.isin(h)],subset(sc,h),f)
        a={k:score(d,p) for k,p in variants(d).items()}
        assert np.isclose(a['anchor'],[.6081683189677297,.7000500353221498,.6336490770995477][f],atol=1e-9)
        cv.append(a);print(f,sorted(a.items(),key=lambda x:x[1])[:4],flush=True)
    a=pd.DataFrame(cv);m=a.mean();sel=min((k for k in a if k!='anchor'),key=lambda k:m[k])
    print('Locked before Developmment',sel,m[sel],flush=True)
    d=run(tr,dev);v=variants(d); assert abs(score(d,v['anchor'])-.6926519750332601)<1e-8
    z={'selection':sel,'folds':a[['anchor',sel]].to_dict('list'),'cv_mean':m.to_dict(),'dev':{k:score(d,v[k]) for k in ('anchor',sel)},'ci':ci(d,v[sel],v['anchor'])}
    d[K+['k','n','source_p_positive']].assign(anchor=d.anchor,candidate=v[sel]).to_csv(OUT/'transfer_dev.csv',index=False)
    (OUT/'transfer_result.json').write_text(json.dumps(z,indent=2))
    print(json.dumps(z,indent=2))
