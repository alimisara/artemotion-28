"""Independent ST2 histogram boosting: no archived predictions in inference."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
from research.st2.model import simulate, from_phase, SCENARIO as S, TARGET as T
from research.data import KEYS
from research.metrics import st2_scores
from research.submission import validate_zip, write_submission
K=KEYS['st2']
G='tables/multilingual/dataset_eligible_group_votes.csv'
F='tables/multilingual/dataset_painting_fold_assignments.csv'
ARCH='research/st2/experiments/2026-12-15/title-offset-06917'
BANK='results/st2-visual-ablation/openclip_embeddings.npz'
OUT=Path('trial/blind_boost')

def train_votes():
    return pd.read_csv(G).query("split == 'train'").copy()

def select(s,names):
    return type(s)(s.sources[s.sources.painting.isin(names)],s.targets[s.targets.painting.isin(names)],s.triples)

def macro_weights(s):
    d=s.sources.merge(s.targets,on=S,validate='many_to_many')
    c=d.groupby(['source_language','target_language']).painting.transform('size')
    d['w']=1/c/d.groupby('target_language').source_language.transform('nunique')/d.target_language.nunique()
    return d.groupby(T).w.sum()

def panels(s,pri,langs):
    t=s.targets.copy().reset_index(drop=True)
    src=s.sources.copy()
    src['r']=src.source_p_positive-src.source_language.map(pri).fillna(pri.mean())
    P=src.pivot(index=S,columns='source_language',values='source_p_positive').reindex(columns=langs)
    A=src.pivot(index=S,columns='source_language',values='r').reindex(columns=langs)
    ix=pd.MultiIndex.from_frame(t[S]); p=P.reindex(ix).to_numpy(); a=A.reindex(ix).to_numpy()
    code=langs.get_indexer(t.target_language)
    assert (code>=0).all() and np.isnan(p[np.arange(len(t)),code]).all()
    c=np.isfinite(a).sum(1); assert (c>0).all()
    m=np.nanmean(a,axis=1); sd=np.nanstd(a,axis=1)
    X=np.column_stack([code,t.target_language.map(pri),c,m,sd,np.nanmean(p,axis=1),
        np.nanmin(p,axis=1),np.nanmax(p,axis=1),np.nanmedian(p,axis=1),
        np.nansum(p==0,axis=1)/c,np.nansum(p==1,axis=1)/c,a])
    return t,X

def artwork(fit,query,bank):
    with np.load(bank,allow_pickle=False) as b:
        ids=pd.Index(b['paintings']); raw=b['x'].astype(float); concept=b['semantic'].astype(float)
    assert ids.is_unique and np.isfinite(raw).all() and np.isfinite(concept).all()
    i=ids.get_indexer(fit); j=ids.get_indexer(query)
    assert min(i)>=0 and min(j)>=0, 'Missing image embedding; regenerate for released paintings'
    raw=raw/np.linalg.norm(raw,axis=1,keepdims=True)
    pca=PCA(n_components=32,whiten=True,random_state=29,svd_solver='randomized').fit(raw[i])
    # Title comes only from the public painting identifier.
    titles=lambda names:[str(n).split('_',1)[-1].replace('-',' ') for n in names]
    tf=TfidfVectorizer(analyzer='char',ngram_range=(3,4),min_df=3,max_features=6000,sublinear_tf=True)
    Z=tf.fit_transform(titles(fit)); sv=TruncatedSVD(n_components=16,random_state=29).fit(Z)
    a=np.column_stack([pca.transform(raw[i]),concept[i],sv.transform(Z)])
    b=np.column_stack([pca.transform(raw[j]),concept[j],sv.transform(tf.transform(titles(query)))])
    return pd.DataFrame(a,index=fit),pd.DataFrame(b,index=query)

def train_predict(fit,s,q,bank,arms):
    assert not set(fit.painting)&set(q.targets.painting)
    sums=fit.groupby('language')[['k','n']].sum(); pri=(sums.k+3.5)/(sums.n+5)
    langs=pd.Index(sorted(pri.index)); t,A=panels(s,pri,langs); u,B=panels(q,pri,langs)
    w=macro_weights(s).reindex(pd.MultiIndex.from_frame(t[T])).to_numpy()
    y=(t.k/t.n).to_numpy()
    assert np.isfinite(w).all() and abs(w.sum()-1)<1e-10
    # Expand fractional outcomes as two weighted Bernoulli events; no rounding.
    w=np.r_[w*y,w*(1-y)]*(2*len(t))
    label=np.r_[np.ones(len(t),dtype=int),np.zeros(len(t),dtype=int)]
    preds={}
    for arm in arms:
        a,b=A,B
        if arm=='multimodal':
            z,v=artwork(np.sort(t.painting.unique()),np.sort(u.painting.unique()),bank)
            a=np.column_stack([a,z.loc[t.painting].to_numpy()])
            b=np.column_stack([b,v.loc[u.painting].to_numpy()])
        model=HistGradientBoostingClassifier(learning_rate=.07,max_iter=110,max_leaf_nodes=15,
            min_samples_leaf=120,l2_regularization=8,early_stopping=False,random_state=29,
            categorical_features=[0])
        model.fit(np.vstack([a,a]),label,sample_weight=w)
        preds[arm]=model.predict_proba(b)[:,1].clip(.01,.99)
    return u,preds

def cv(bank):
    g=train_votes(); folds=pd.read_csv(F)
    fit_masks=simulate(g,8,139); test_masks=simulate(g,4,815)
    from dot_cv import prepare
    from refine import adjust
    from scipy.special import expit
    ref=prepare() # Only used for comparison; never passed to train_predict.
    ref['reference']=expit(adjust(ref.f_scale.to_numpy(),.5,1,.5)+.2*np.tanh(ref.f_surprise.to_numpy())*ref.f_prior.to_numpy()).clip(.01,.99)
    report=[]
    for f in range(3):
        hold=set(folds.loc[folds.fold.eq(f),'painting']); fit=g[~g.painting.isin(hold)]
        q=select(test_masks,hold); s=select(fit_masks,set(fit.painting))
        u,p=train_predict(fit,s,q,bank,['panel','multimodal'])
        d=ref[ref.fold.eq(f)].merge(u[T].assign(**p),on=T,validate='many_to_one')
        assert len(d)==len(ref[ref.fold.eq(f)]) and d.painting.nunique()==u.painting.nunique()
        y=d.k/d.n
        loss=lambda p:float(-d.w@(y*np.log2(p)+(1-y)*np.log2(1-p)))
        r={'fold':f,'paintings':int(d.painting.nunique()),'reference':loss(d.reference)}
        for name in p:
            r[name]=loss(d[name]); r[name+'_blend']=loss(.8*d.reference+.2*d[name])
        print(json.dumps(r),flush=True); report.append(r)
    assert abs(np.mean([r['reference'] for r in report])-.6456085250591584)<1e-10
    # Lock independent arm on Train, regardless of relative incumbent performance.
    selected='multimodal' if all(r['multimodal']<r['panel'] for r in report) else 'panel'
    promo=all(r[selected]<r['reference'] for r in report)
    data={'folds':report,'selected_independent':selected,'promote':promo,
        'mean':{k:float(np.mean([r[k] for r in report])) for k in report[0] if k not in ('fold','paintings')}}
    (OUT/'train.json').write_text(json.dumps(data,indent=2)+'\n')

def predict(bank,phase_path,output,arm):
    g=train_votes(); phase=pd.read_csv(phase_path); q=from_phase(phase)
    u,p=train_predict(g,simulate(g,8,139),q,bank,[arm])
    d=q.triples.merge(u[T].assign(p_positive=p[arm]),on=T,validate='many_to_one')
    assert len(d)==len(phase) and not d.duplicated(K).any()
    write_submission(output,'st2',phase,{'predictions.csv':d[K+['p_positive']]})
    validate_zip(output,'st2',phase)
    print(json.dumps({'rows':len(d),'paintings':int(d.painting.nunique()),'languages':int(d.target_language.nunique()),'sha256':hashlib.sha256(Path(output).read_bytes()).hexdigest()}))

def evaluate(phase_path,output):
    phase=pd.read_csv(phase_path); validate_zip(output,'st2',phase)
    d=phase.merge(pd.read_csv(output),on=K,validate='one_to_one')
    gold=pd.read_csv(G).query("split == 'val'")
    d=d.merge(gold[['painting','language','k','n']].rename(columns={'language':'target_language'}),validate='many_to_one')
    assert len(d)==2320 and d.painting.nunique()==83 and d.target_language.nunique()==21
    z=st2_scores(d); z.pop('by_target'); print(z)
    (OUT/'dev.json').write_text(json.dumps(z,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['cv','predict','evaluate'])
    ap.add_argument('--bank',default=BANK); ap.add_argument('--phase',default='phase_inputs/dev/st2_test.csv')
    ap.add_argument('--output',default=str(OUT/'ST2_Blind_Boost.zip')); ap.add_argument('--arm',choices=['panel','multimodal'])
    a=ap.parse_args()
    if a.mode=='cv': cv(a.bank)
    elif a.mode=='predict':
        assert a.arm, 'Pass the Train-locked independent arm'
        predict(a.bank,a.phase,a.output,a.arm)
    else: evaluate(a.phase,a.output)
