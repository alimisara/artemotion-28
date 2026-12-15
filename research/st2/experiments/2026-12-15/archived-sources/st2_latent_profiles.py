"""Latent population response profiles trained on official Train paintings."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.special import logit,expit,softmax
from scipy.linalg import cho_factor,cho_solve
from research.data import KEYS
from research.metrics import vote_log_loss,st2_scores
from research.st2.model import TARGET,SCENARIO,simulate,from_phase,Scenarios

root=Path('repo')
allg=pd.read_csv(root/'tables/multilingual/dataset_eligible_group_votes.csv')
tr=allg.query("split=='train'").copy()
devraw=pd.read_csv(root/'phase_inputs/dev/st2_test.csv')
dev=from_phase(devraw)
anchor_file='ST2_Development_Reseau_Masque_Poids_Adaptatif_0.69322.zip'
anchor=pd.read_csv(anchor_file).rename(columns={'p_positive':'anchor'})
gate=pd.read_csv('st2_adaptive_gate_oof.csv.gz')
folds=pd.read_csv(root/'results/original-st2/painting_folds.csv')
lang=sorted(tr.language.unique())
items=sorted(set(tr.painting)|set(devraw.painting)); xi={p:i for i,p in enumerate(items)}; il={l:i for i,l in enumerate(lang)}
assert not set(tr.painting)&set(devraw.painting)
def bank(fname,key='features'):
    z=np.load(fname,allow_pickle=False)
    x=pd.DataFrame(z[key],index=z['paintings']).reindex(items).to_numpy(dtype='float32')
    m=np.isfinite(x).all(1)
    x=np.nan_to_num(x)
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-6)
    return np.exp(5*(x@x.T-1))*(m[:,None]&m[None,:])
kimg=.40*bank('siglip2_frozen_features.npz')+.40*bank('openclip_frozen_features.npz')+.20*bank('dinov2_st2_features.npz')
lg=lambda x:logit(np.clip(x,.01,.99))
def profiles(fit,h):
    pk=fit.pivot(index='painting',columns='language',values='k').reindex(columns=lang).fillna(0)
    pn=fit.pivot(index='painting',columns='language',values='n').reindex(index=pk.index,columns=lang).fillna(0)
    k,n=pk.values,pn.values
    global_p=(k.sum(0)+1)/(n.sum(0)+2)
    ix=np.array([xi[x] for x in pk.index])
    center=((k-n*global_p).sum(1)/n.sum(1))
    qq=np.quantile(center,np.linspace(.07,.93,h))
    R=softmax(-((center[:,None]-qq[None,:])/.085)**2,axis=1)
    for it in range(70):
        kh=R.T@k;nh=R.T@n
        row_shift=lg((kh.sum(1)+1)/(nh.sum(1)+2))-lg(k.sum()/n.sum())
        marginal=expit(row_shift[:,None]+lg(global_p))
        p=(kh+42*marginal)/(nh+42)
        mix=(R.sum(0)+2)/(len(R)+2*h)
        # 0.44 tempers binomial likelihood so repeated votes in a language
        # do not imply independent evidence about the shared class.
        ll=.44*(k@np.log(p).T+(n-k)@np.log1p(-p).T)+np.log(mix)
        R=softmax(ll,axis=1)
    return ix,mix,p,R,global_p

def infer(fit,sc,h):
    ix,pi,p,r,global_p=profiles(fit,h)
    k=kimg[np.ix_(ix,ix)].astype(float)
    k.flat[::len(ix)+1]+=1.5
    coeff=cho_solve(cho_factor(k,lower=True),r-pi)
    q=sc.targets[TARGET].copy()
    visible=sc.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    xp=np.array([xi[a] for a,b in visible.index])
    assert not np.intersect1d(ix,xp).size
    vs=visible.to_numpy()
    mask=np.isfinite(vs).astype(float)
    s=np.nan_to_num(vs)
    test_ix=visible.index.get_indexer(pd.MultiIndex.from_frame(q[SCENARIO]))
    lt=q.target_language.map(il).to_numpy()
    assert (test_ix>=0).all() and not mask[test_ix,lt].any()
    sv=s@np.log(p).T+(mask-s)@np.log1p(-p).T
    # Control with the same latent modes but no visual class evidence.
    pp=np.maximum(.018,pi + kimg[np.ix_(xp,ix)]@coeff)
    pp/=pp.sum(1,keepdims=True)
    for temp in (1.4,2.5,4.0):
        base=softmax(np.log(pi)+temp*sv,axis=1)@p
        local=softmax(np.log(pp)+temp*sv,axis=1)@p
        q[f'plain-{h}-{temp}']=base[test_ix,lt]
        q[f'img-{h}-{temp}']=local[test_ix,lt]
    return q

def attach(fit,sc,isdev=False,f=None):
    assert not set(fit.painting)&set(sc.targets.painting)
    z=sc.targets[TARGET].copy()
    for h in (3,6,10):
        z=z.merge(infer(fit,sc,h),on=TARGET,validate='one_to_one')
    t=sc.triples if len(sc.triples) else sc.sources.merge(sc.targets,on=SCENARIO,validate='many_to_many')
    out=t.merge(z,on=TARGET,validate='many_to_one')
    if isdev:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        out=out.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        out=out.merge(anchor,on=KEYS['st2'],validate='one_to_one')
        assert len(out)==len(t)==2320 and out.painting.nunique()==83
    else:
        go=gate.loc[gate.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        l=len(out)
        out=out.merge(go,on=KEYS['st2']+['mask'],validate='one_to_one')
        assert len(out)==l==len(go)
    return out
def arms(o):
    a=lg(o.anchor);res={'anchor':o.anchor}
    for h in (3,6,10):
        for t in (1.4,2.5,4.0):
            v=lg(o[f'img-{h}-{t}'])
            n=lg(o[f'plain-{h}-{t}'])
            for w in (.2,.4):
                res[f'blend|{h}|{t}|{w}']=expit((1-w)*a+w*v)
                res[f'offset|{h}|{t}|{w}']=expit(a+w*(v-n))
    return res
def score(o,p):return st2_scores(o.assign(p_positive=p))['log_loss']
def subset(s,t):
    return Scenarios(s.sources.loc[s.sources.painting.isin(t)],s.targets.loc[s.targets.painting.isin(t)],s.triples)
def ci(o,p,q):
    d=vote_log_loss(o.k,o.n,p)-vote_log_loss(o.k,o.n,q)
    pivot=o.assign(delta=d).pivot(index='painting',columns=['target_language','source_language'],values='delta')
    a=pivot.to_numpy(); b=np.random.default_rng(871).multinomial(len(a),np.ones(len(a))/len(a),6000)
    n=b@np.isfinite(a); sums=b@np.nan_to_num(a)
    av=np.divide(sums,n,out=np.full_like(sums,np.nan),where=n>0)
    labs=pivot.columns.get_level_values(0)
    return np.quantile(np.nanmean(np.column_stack([np.nanmean(av[:,labs==l],axis=1) for l in labs.unique()]),axis=1),[.025,.975]).tolist()
if __name__=='__main__':
    cv=[]; sc=simulate(tr,4,815); out=[]
    for f,b in folds.groupby('fold'):
        hold=set(b.painting); fit=tr.loc[~tr.painting.isin(hold)]
        o=attach(fit,subset(sc,hold),f=f)
        cv.append({k:score(o,p) for k,p in arms(o).items()})
        assert abs(cv[-1]['anchor']-[.6086327850985142,.7012410435672096,.6341768652449263][int(f)])<1e-7
        out.append(o.assign(fold=f))
        print(f,sorted(cv[-1].items(),key=lambda u:u[1])[:4],flush=True)
    av=pd.DataFrame(cv).mean().sort_values()
    choose=['anchor']+[min((k for k in av.index if k.startswith(t)),key=lambda k:av[k]) for t in ('blend','offset')]
    o=attach(tr,dev,True); px=arms(o)
    assert abs(score(o,o.anchor)-.6932202408789294)<1e-8
    result={'cv':[{k:f[k] for k in choose} for f in cv],'cv_mean':{k:float(av[k]) for k in choose},
      'dev':{k:score(o,px[k]) for k in choose},'dev_ci95':{k:ci(o,px[k],px['anchor']) for k in choose[1:]}}
    print(json.dumps(result,indent=2))
    Path('st2_latent_profiles_result.json').write_text(json.dumps(result,indent=2))
    o[KEYS['st2']+['k','n','source_p_positive']].assign(**{k:px[k] for k in choose[1:]}).to_csv('st2_latent_profiles_scored.csv',index=False)
