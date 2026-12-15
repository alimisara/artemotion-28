"""Train painting analogs weighted by the likelihood of all revealed votes."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.special import softmax,expit
from st2_latent_profiles import kimg
from st2_continuous_posterior import tr,dev,allg,items,xi,lang,il,folds,subset,ci,score,lg,anchor,oof
from research.st2.model import SCENARIO,TARGET,simulate
from research.data import KEYS
K=KEYS['st2'];OUT=Path('art_20261215/st2');L=len(lang)
all_train=pd.read_csv('repo/annotations/artelingo28_train_val.csv',usecols=['painting','language','emotion','split'])
all_train=all_train.loc[all_train.split.eq('train')].copy()
positives={'amusement','awe','contentment','excitement'}
negatives={'anger','disgust','fear','sadness'}
all_train=all_train.loc[all_train.emotion.isin(positives|negatives)]
all_train['event']=all_train.emotion.isin(positives)
all_train=all_train.groupby(['painting','language']).event.agg(k='sum',n='size').reset_index()
assert set(all_train.painting).isdisjoint(dev.targets.painting)
def run(fit,s,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    pp=fit.pivot(index='painting',columns='language',values='k').reindex(columns=lang)
    nn=fit.pivot(index='painting',columns='language',values='n').reindex(index=pp.index,columns=lang)
    P=pp.fillna(0).to_numpy();N=nn.fillna(0).to_numpy(); n0=N.sum(0)
    fit_ids=np.array([xi[x] for x in pp.index])
    base=(P.sum(0)+2)/(n0+4)
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    v=s.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(columns=lang)
    z=v.to_numpy(); m=np.isfinite(z).astype(float); z=np.nan_to_num(z)
    obs=s.targets[TARGET].copy(); cid=v.index.get_indexer(pd.MultiIndex.from_frame(obs[SCENARIO]))
    l=obs.target_language.map(il).to_numpy()
    assert not m[cid,l].any()
    qid=np.array([xi[p] for p,h in v.index]); sim=kimg[np.ix_(qid,fit_ids)]
    wide=all_train.loc[all_train.painting.isin(pp.index)]
    wk=wide.pivot(index='painting',columns='language',values='k').reindex(index=pp.index,columns=lang).fillna(0).to_numpy()
    wn=wide.pivot(index='painting',columns='language',values='n').reindex(index=pp.index,columns=lang).fillna(0).to_numpy()
    # Every historical painting has a regularized latent center. Do not use
    # the historical language's own votes to compute its center before updating.
    for typ, k,n in [('eligible',P,N),('partial',P+.45*(wk-P),N+.45*(wn-N))]:
        d=k-n*base
        off=(d.sum(1,keepdims=True)-d)/(n.sum(1,keepdims=True)-n+8)
        ctr=expit(lg(base)[None,:]+off*4.25)
        post=(k+7*ctr)/(n+7)
        y=.65*post+.35*ctr
        ell=z@np.log(post).T+(m-z)@np.log1p(-post).T
        for temp in (1.6,3.0,5.0):
            for strength in (0.,3.0,8.0):
                W=softmax(temp*ell+strength*sim,axis=1)
                pred=W@y
                obs[f'{typ}|{temp}|{strength}']=pred[cid,l]
    d=t.merge(obs,on=TARGET,validate='many_to_one')
    if f is None:
        gg=allg.query("split=='val'").rename(columns={'language':'target_language'})
        d=d.merge(gg[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one').merge(anchor,on=K,validate='one_to_one')
        assert len(d)==2320 and d.painting.nunique()==83
    else:
        ref=oof.loc[oof.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        d=d.merge(ref,on=K+['mask'],validate='one_to_one')
    assert len(d)==len(t)
    return d
def arms(d):
    x=lg(d.anchor);o={'anchor':d.anchor}
    for col in [c for c in d.columns if c.startswith(('eligible|','partial|'))]:
        g=lg(d[col])
        a,b,c=col.split('|')
        g0=lg(d[f'eligible|{b}|0.0'])
        for w in (.15,.35):
            o[f'blend|{col}|{w}']=expit((1-w)*x+w*g)
            o[f'offset|{col}|{w}']=expit(x+w*(g-g0))
    return o
if __name__=='__main__':
    sc=simulate(tr,4,815); cv=[]
    for f,b in folds.groupby('fold'):
        h=set(b.painting)
        d=run(tr.loc[~tr.painting.isin(h)],subset(sc,h),f)
        p=arms(d);c={k:score(d,x) for k,x in p.items()}
        assert np.isclose(c['anchor'],[.6081683189677297,.7000500353221498,.6336490770995477][f],atol=1e-9)
        print(f,sorted(c.items(),key=lambda x:x[1])[:4],flush=True);cv.append(c)
    a=pd.DataFrame(cv); sel=min((x for x in a if x not in ('anchor',) and not x.startswith('offset|eligible') or x.startswith('offset|eligible') and '|0.0|' not in x),key=lambda x:a[x].mean())
    print('Locked before Development',sel,a[sel].mean(),flush=True)
    d=run(tr,dev);p=arms(d); assert abs(score(d,p['anchor'])-.6926519750332601)<1e-8
    r={'selection':sel,'folds':a[['anchor',sel]].to_dict('list'),'cv_mean':a.mean().to_dict(),'dev':{k:score(d,p[k]) for k in ('anchor',sel)},'ci':ci(d,p[sel],p['anchor'])}
    d[K+['k','n','source_p_positive']].assign(anchor=d.anchor,candidate=p[sel]).to_csv(OUT/'analogs_dev.csv',index=False)
    (OUT/'analogs_result.json').write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2),flush=True)
