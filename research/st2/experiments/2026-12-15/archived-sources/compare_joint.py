import json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from research.data import painting_folds,KEYS
from research.metrics import st2_scores,vote_log_loss
from research.st2.model import TARGET,SCENARIO,Scenarios,features,priors,simulate,from_phase,logistic_matrix
root=Path("repo")
groups=pd.read_csv(root/"tables/multilingual/dataset_eligible_group_votes.csv")
phase=pd.read_csv(root/"phase_inputs/dev/st2_test.csv")
dev=from_phase(phase)
gold=groups.loc[groups.split.eq("val")].rename(columns={"language":"target_language"})
full_train=groups.loc[groups.split.eq("train")]
folds_full=pd.read_csv(root/"results/original-st2/painting_folds.csv")
pd.testing.assert_frame_equal(folds_full.reset_index(drop=True),painting_folds(full_train,3,42).reset_index(drop=True))
banks={}
for name,fn in [("siglip2","siglip2_frozen_features.npz"),("openclip","openclip_frozen_features.npz")]:
    if not Path(fn).exists(): continue
    z=np.load(fn,allow_pickle=False)
    ids,x=z["paintings"],z["features"]
    assert len(ids)==len(x)==len(set(ids)) and x.ndim==2 and np.isfinite(x).all() and (np.linalg.norm(x,axis=1)>0).all()
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    banks[name]=pd.DataFrame(x,index=pd.Index(ids,name="painting"))
assert "siglip2" in banks
common=set.intersection(*(set(x.index) for x in banks.values()))
assert set(phase.painting).issubset(common)
train=full_train.loc[full_train.painting.isin(common)]
folds=folds_full.loc[folds_full.painting.isin(common)]
sc=simulate(full_train,3,42)
def subset(ts):
    return Scenarios(*(f.loc[f.painting.isin(ts)] if len(f) else f for f in (sc.sources,sc.targets,sc.triples)))
arms={"votes":(),**{n:((n,32),) for n in banks}}
if len(banks)==2: arms["fusion"]=(("siglip2",16),("openclip",16))
def evaluate(fit,sc_pred,development=False):
    fit_ids=sorted(set(fit.painting))
    prior,pool=priors(fit)
    x=features(subset(set(fit_ids)),prior,pool)
    z=features(sc_pred,prior,pool)
    xb,zb=[logistic_matrix(r,prior.index) for r in (x,z)]
    def add(r,b,v):
        if v is None:return b
        cat=pd.Categorical(r.target_language,categories=prior.index)
        targets=pd.get_dummies(cat,dtype=float).to_numpy()
        interact=(targets[:,:,None]*v[:,None,:]).reshape(len(v),-1)
        return np.column_stack([b,.35*v,.18*interact])
    pred=z[TARGET].copy()
    for name,components in arms.items():
        xv,zv=[],[]
        for enc,k in components:
            bank=banks[enc]
            p=PCA(n_components=k,whiten=True,svd_solver="randomized",random_state=42)
            p.fit(bank.loc[fit_ids].to_numpy())
            for rows,v in [(x,xv),(z,zv)]:
                v.append(np.clip(p.transform(bank.loc[rows.painting].to_numpy()),-5,5))
        xx,zz=[add(r,b,np.column_stack(v) if v else None) for r,b,v in [(x,xb,xv),(z,zb,zv)]]
        lr=LogisticRegression(C=.03,max_iter=150,random_state=42)
        lr.fit(np.vstack((xx,xx)),np.repeat([1,0],len(x)),sample_weight=np.r_[x.k,x.n-x.k])
        assert lr.n_iter_[0]<lr.max_iter
        pred[name]=lr.predict_proba(zz)[:,1]
    tr=sc_pred.triples if len(sc_pred.triples) else sc_pred.sources.merge(sc_pred.targets,on=SCENARIO,validate="many_to_many")
    out=tr.merge(pred,on=TARGET,validate="many_to_one")
    if development:
        out=out.merge(gold[["painting","target_language","k","n"]],on=["painting","target_language"],validate="many_to_one")
        zpath=root/"results/st2-visual-ablation/st2_dev_submission.zip"
        incumbent=pd.read_csv(zpath).rename(columns={"p_positive":"reference"})
        out=out.merge(incumbent,on=KEYS["st2"],validate="one_to_one")
    assert len(out)==len(tr) and not out.duplicated(KEYS["st2"]+["mask"]).any()
    names=[*arms]+(["reference"] if development else [])
    return {n:st2_scores(out.assign(p_positive=out[n]))["log_loss"] for n in names},out
def ci(out,a,b):
    d=vote_log_loss(out.k,out.n,out[a])-vote_log_loss(out.k,out.n,out[b])
    matrix=out.assign(delta=d).pivot(index="painting",columns=["target_language","source_language"],values="delta")
    mat=matrix.to_numpy()
    draws=np.random.default_rng(2026).multinomial(len(mat),np.full(len(mat),1/len(mat)),size=5000)
    counts=draws@np.isfinite(mat).astype(float)
    sums=draws@np.nan_to_num(mat)
    means=np.divide(sums,counts,out=np.full_like(sums,np.nan),where=counts>0)
    langs=matrix.columns.get_level_values(0)
    def avg(m):
        n=np.isfinite(m).sum(axis=1)
        return np.divide(np.nansum(m,axis=1),n,out=np.full(n.shape,np.nan),where=n>0)
    bylang=np.column_stack([avg(means[:,langs==l]) for l in langs.unique()])
    return np.quantile(avg(bylang),[.025,.975]).tolist()
from scipy.special import expit,logit
assert set(banks)=={"openclip","siglip2"}
arms={"fusion":(("siglip2",16),("openclip",16))}
lambdas=(0.,.5,1.25,2.5)
bankids=sorted(common); index={p:i for i,p in enumerate(bankids)}
views=[bank.loc[bankids].to_numpy(dtype="float32") for bank in banks.values()]
sim=(views[0]@views[0].T+views[1]@views[1].T)/2
langs=sorted(train.language.unique()); lang_idx={l:i for i,l in enumerate(langs)}
tr_votes=train.pivot(index="painting",columns="language",values="p_positive").reindex(index=bankids,columns=langs).to_numpy()
def score(out,p,evaluation=False):
    return st2_scores(out.assign(p_positive=p),evaluation=evaluation)["log_loss"]
def lg(p): return logit(np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6))

def train_residuals(fit_frame, outer_seed):
    fold=painting_folds(fit_frame,3,outer_seed)
    blocks=[]
    for _,block in fold.groupby("fold"):
        hh=set(block.painting)
        fit=fit_frame.loc[~fit_frame.painting.isin(hh)]
        pr,pool=priors(fit)
        a=features(subset(set(fit.painting)),pr,pool)
        b=features(subset(hh),pr,pool)
        one=logistic_matrix(a,pr.index)
        reg=LogisticRegression(C=.03,max_iter=150,random_state=42)
        reg.fit(np.vstack((one,one)),np.repeat([1,0],len(a)),sample_weight=np.r_[a.k,a.n-a.k])
        ph=reg.predict_proba(logistic_matrix(b,pr.index))[:,1]
        blocks.append(b.assign(residual=b.k/b.n-ph,info=ph*(1-ph)))
    r=pd.concat(blocks).groupby(["painting","target_language"],as_index=False)[["residual","info"]].mean()
    r["residual"]-=r.groupby("target_language").residual.transform("mean")
    return r

def retrieval(out, r, strengths):
    assert not set(r.painting)&set(out.painting)
    rec=out[TARGET].drop_duplicates().copy().reset_index(drop=True)
    visible=out[SCENARIO+["source_language","source_p_positive"]].drop_duplicates()
    assert not visible.duplicated(SCENARIO+["source_language"]).any()
    vp=visible.pivot(index=SCENARIO,columns="source_language",values="source_p_positive").reindex(columns=langs)
    for a in strengths: rec[str(a)]=0.
    for lang,rr in rec.groupby("target_language"):
        ca=r.loc[r.target_language.eq(lang)]
        if len(ca)<3: continue
        q=[index[z] for z in rr.painting]
        ix=[index[z] for z in ca.painting]
        x=sim[np.ix_(q,ix)]
        y=vp.loc[pd.MultiIndex.from_frame(rr[SCENARIO])].to_numpy()
        assert np.isnan(y[:,lang_idx[lang]]).all()
        diff=(y[:,None,:]-tr_votes[ix][None,:,:])**2
        n=np.isfinite(diff).sum(axis=2)
        mismatch=(np.nansum(diff,axis=2)+2*.075)/(n+2)
        penalty=mismatch+.03/(n+1)
        for a in strengths:
            s=x-a*penalty
            inds=np.argsort(-s,axis=1)[:,:64]
            vals=np.take_along_axis(s,inds,axis=1)
            w=np.exp((vals-vals[:,[0]])/.10)
            dd=np.divide((w*ca.residual.to_numpy()[inds]).sum(1),(w*ca["info"].to_numpy()[inds]).sum(1)+2*.20)
            rec.loc[rr.index,str(a)]=np.clip(dd,-.35,.35)
    return out.merge(rec,on=TARGET,validate="many_to_one",sort=False)

fold_metrics=[]
for fold,block in folds.groupby("fold"):
    hold=set(block.painting)
    fit=train.loc[~train.painting.isin(hold)]
    r=train_residuals(fit,246+int(fold))
    _,o=evaluate(fit,subset(hold))
    o=retrieval(o,r,lambdas)
    p=lg(o.fusion)
    m={str(a):score(o,expit(p+.5*o[str(a)])) for a in lambdas}
    fold_metrics.append(m)
    print("CV",fold,m,flush=True)
means=pd.DataFrame(fold_metrics).mean().to_dict()
winner=min(lambdas,key=lambda a:means[str(a)])
positive=min(lambdas[1:],key=lambda a:means[str(a)])
print("selected",winner,"best nonzero",positive,flush=True)
r=train_residuals(train,246)
o=pd.read_csv("vision_comparison_scored.csv")
assert len(o)==2320 and o.painting.nunique()==83 and not o.duplicated(KEYS["st2"]).any()
o=retrieval(o,r,tuple(dict.fromkeys([0.,winner,positive])))
p=lg(o.reference)
o["incumbent"]=expit(p+.5*o["0.0"])
o["candidate"]=expit(p+.5*o[str(winner)])
o["best_nonzero"]=expit(p+.5*o[str(positive)])
base=score(o,o.reference)
assert abs(base-.7047110310894422)<1e-8
assert abs(score(o,o.incumbent)-.7028813193822732)<1e-8
names=("reference","incumbent","candidate","best_nonzero")
res={"cv":fold_metrics,"cv_mean":means,"selected":winner,"best_nonzero":positive,
  "development":{n:score(o,o[n]) for n in names},
  "development_with_evaluation_support":{n:score(o,o[n],True) for n in names},
  "development_ci95":{n:ci(o,n,"incumbent") for n in ("candidate","best_nonzero")}}
Path("st2_joint_neighbor_result.json").write_text(json.dumps(res,indent=2))
o.to_csv("st2_joint_neighbor_scored.csv",index=False)
print(json.dumps(res,indent=2),flush=True)

