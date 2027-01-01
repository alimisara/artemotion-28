"""Blind DINOv2 grouped-binomial predictor; matched panel-only control."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.decomposition import PCA
HERE=Path(__file__).resolve().parent
for p in (HERE.parent/'2026-12-30',HERE.parent/'beta_binomial'):
    if (p/'beta_binomial.py').exists():sys.path.insert(0,str(p));break
from beta_binomial import data,select,macro,encode,learn,F,T,K,evaluate as _unused
from research.st2.model import simulate,from_phase
from research.submission import validate_zip,write_submission
from research.metrics import st2_scores
OUT=Path('trial/encoder_probe')
BLEND=.20

def dino_features(names,query,bank,query_bank=None):
    with np.load(bank,allow_pickle=False) as d:
        ids=pd.Index(d['paintings']);x=[d['features'],d['patch_mean']]
    if query_bank is None:
        qids=ids;y=x
    else:
        with np.load(query_bank,allow_pickle=False) as d:
            qids=pd.Index(d['paintings']);y=[d['features'],d['patch_mean']]
    assert ids.is_unique and qids.is_unique
    i=ids.get_indexer(names);j=qids.get_indexer(query)
    assert min(i)>=0 and min(j)>=0
    a=[];b=[]
    for z,t in zip(x,y):
        assert z.shape[1]==t.shape[1]==384 and np.isfinite(z).all() and np.isfinite(t).all()
        pca=PCA(n_components=16,whiten=True,random_state=31,svd_solver='randomized').fit(z[i].astype(float))
        a.append(pca.transform(z[i]).clip(-4,4));b.append(pca.transform(t[j]).clip(-4,4))
    return pd.DataFrame(np.column_stack(a),index=names),pd.DataFrame(np.column_stack(b),index=query)

def fit(g,s,q,bank,query_bank=None,check=False):
    assert not set(g.painting)&set(q.targets.painting)
    sums=g.groupby('language')[['k','n']].sum()
    prior=(sums.k+3.5)/(sums.n+5);langs=pd.Index(sorted(prior.index))
    names=np.sort(s.targets.painting.unique());query=np.sort(q.targets.painting.unique())
    a,b=dino_features(names,query,bank,query_bank)
    pred={};its={}
    for arm,x,z in [('panel',a.iloc[:,:0],b.iloc[:,:0]),('dino',a,b)]:
        r,X,D,o=encode(s,prior,langs,x);t,Y,E,p=encode(q,prior,langs,z)
        w=macro(s).reindex(pd.MultiIndex.from_frame(r[T])).to_numpy();assert np.isfinite(w).all()
        co,_,it=learn(X,D,o,r.k.to_numpy(),r.n.to_numpy(),w,'binomial',check=check)
        pred[arm]=(.001+.998*expit(p+Y@co)).clip(.01,.99);its[arm]=it
    return t,pred,its

def cv(bank):
    from dot_cv import prepare
    from refine import adjust
    g=data();ft=pd.read_csv(F);d=prepare()
    d['reference']=expit(adjust(d.f_scale.to_numpy(),.5,1,.5)+.2*np.tanh(d.f_surprise.to_numpy())*d.f_prior.to_numpy()).clip(.01,.99)
    tr=simulate(g,8,139);hold=simulate(g,4,815);report=[]
    for f in range(3):
        names=set(ft[ft.fold.eq(f)].painting);a=g[~g.painting.isin(names)]
        t,pred,its=fit(a,select(tr,set(a.painting)),select(hold,names),bank,check=(f==0))
        z=d[d.fold.eq(f)].merge(t[T].assign(**pred),on=T,validate='many_to_one')
        assert len(z)==len(d[d.fold.eq(f)])
        w=z.w.to_numpy();y=(z.k/z.n).to_numpy()
        loss=lambda p:float(-w@(y*np.log2(p)+(1-y)*np.log2(1-p)))
        a=z.reference.to_numpy();b=z.panel.to_numpy();c=z.dino.to_numpy()
        row={'fold':f,'paintings':int(z.painting.nunique()),'reference':loss(a),'panel':loss(b),'dino':loss(c),'panel_blend':loss((1-BLEND)*a+BLEND*b),'dino_blend':loss((1-BLEND)*a+BLEND*c),'dino_offset':loss(expit(logit(a)+BLEND*(logit(c)-logit(b))).clip(.01,.99)),'iterations':its}
        print(json.dumps(row),flush=True);report.append(row)
    assert abs(np.mean([r['reference'] for r in report])-.6456085250591584)<1e-10
    spec={'folds':report,'mean':{k:float(np.mean([r[k] for r in report])) for k in report[0] if k not in ('fold','paintings','iterations')},
          'promote_blend':all(r['dino_blend']<min(r['reference'],r['panel_blend']) for r in report),
          'promote_offset':all(r['dino_offset']<r['reference'] and r['dino']<r['panel'] for r in report),
          'standalone_dino_supported':all(r['dino']<r['panel'] for r in report)}
    (OUT/'train.json').write_text(json.dumps(spec,indent=2)+'\n')

def predict(bank,phase,output,query_bank=None,anchor=None):
    g=data();ph=pd.read_csv(phase);q=from_phase(ph)
    t,pred,its=fit(g,simulate(g,8,139),q,bank,query_bank)
    spec=json.loads((OUT/'train.json').read_text())
    z=q.triples.merge(t[T].assign(**pred),on=T,validate='many_to_one')
    if anchor is not None:
        validate_zip(anchor,'st2',ph)
        z=z.merge(pd.read_csv(anchor)[K+['p_positive']],on=K,validate='one_to_one')
        a=z.p_positive.to_numpy().clip(.01,.99)
        if spec['promote_blend']:
            pp=(1-BLEND)*a+BLEND*z.dino.to_numpy()
        elif spec['promote_offset']:
            pp=expit(logit(a)+BLEND*(logit(z.dino.to_numpy())-logit(z.panel.to_numpy())))
        else:raise ValueError('No Train-supported incumbent combination')
    else:
        pp=z.dino if spec['standalone_dino_supported'] else z.panel
    out=z[K].assign(p_positive=np.clip(pp,.01,.99))
    write_submission(output,'st2',ph,{'predictions.csv':out});validate_zip(output,'st2',ph)
    print('Verified ZIP schema',len(out),its,flush=True)

def evaluate(phase,output,metrics):
    ph=pd.read_csv(phase);validate_zip(output,'st2',ph)
    g=pd.read_csv('tables/multilingual/dataset_eligible_group_votes.csv').query("split=='val'").rename(columns={'language':'target_language'})
    z=ph.merge(pd.read_csv(output),on=K,validate='one_to_one').merge(g[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
    assert len(z)==2320 and z.painting.nunique()==83 and z.target_language.nunique()==21
    r=st2_scores(z);r.pop('by_target');print(r,flush=True)
    Path(metrics).write_text(json.dumps(r,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['cv','predict','evaluate'])
    ap.add_argument('--bank',default=str(OUT/'dino/dino_features.npz'));ap.add_argument('--query-bank')
    ap.add_argument('--phase',default='phase_inputs/dev/st2_test.csv');ap.add_argument('--output',default=str(OUT/'ST2_Fresh_DINO.zip'))
    ap.add_argument('--metrics',default=str(OUT/'dev.json'));ap.add_argument('--anchor')
    a=ap.parse_args()
    if a.mode=='cv':cv(a.bank)
    elif a.mode=='predict':predict(a.bank,a.phase,a.output,a.query_bank,a.anchor)
    else:evaluate(a.phase,a.output,a.metrics)
