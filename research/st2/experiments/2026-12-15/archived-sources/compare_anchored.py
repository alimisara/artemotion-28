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
assert set(arms)=={"votes","siglip2","openclip","fusion"}
arms={k:arms[k] for k in ("openclip","siglip2")}
def lg(p):
    return logit(np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6))
def score(out,p):
    return st2_scores(out.assign(p_positive=p))["log_loss"]
grid=(0.,.05,.10,.15)
cv=[]
# OOF does not have the historical ensemble. Transfer a small, fixed swap
# coefficient selected on the same-head OpenCLIP proxy without looking at Dev.
for fold,block in folds.groupby("fold"):
    hold=set(block.painting)
    fit=train.loc[~train.painting.isin(hold)]
    _,o=evaluate(fit,subset(hold))
    q=lg(o.openclip); diff=lg(o.siglip2)-q
    d={str(w):score(o,expit(q+w*diff)) for w in grid}
    cv.append(d)
    print("CV",fold,d,flush=True)
mean=pd.DataFrame(cv).mean().to_dict()
w=min(grid,key=lambda w:mean[str(w)])
print("Selected proxy coefficient",w,flush=True)

# Use the already trained full-Train heads from the verified controlled run.
out=pd.read_csv("vision_comparison_scored.csv")
keys=KEYS["st2"]
assert len(out)==2320 and out.painting.nunique()==83 and not out.duplicated(keys).any()
assert set(map(tuple,out[keys].to_numpy()))==set(map(tuple,phase[keys].to_numpy()))
p=root/"results/st2-profile-ensemble/st2_dev_submission.zip"
prior=pd.read_csv(p).rename(columns={"p_positive":"reference_profile"})
orig=pd.read_csv(root/"results/st2-visual-ablation/st2_dev_submission.zip")
out=out.merge(prior,on=keys,validate="one_to_one").merge(orig.rename(columns={"p_positive":"reference_check"}),on=keys,validate="one_to_one")
assert np.allclose(out.reference,out.reference_check,atol=1e-12,rtol=0)
base=score(out,out.reference)
assert abs(base-.7047110310894422)<1e-8
old_profile=lg(out.reference_profile)
old_visual=(lg(out.reference)-.85*old_profile)/.15
old_visual_score=score(out,expit(old_visual))
# Check the inferred historical component against the value logged by Codex.
assert abs(old_visual_score-.71050)<.0001,old_visual_score
assert np.allclose(expit(.85*old_profile+.15*old_visual),out.reference,atol=1e-6,rtol=0)
shift=lg(out.siglip2)-lg(out.openclip)
out["incremental"]=expit(lg(out.reference)+w*shift)
out["fixed_full_component_swap"]=expit(.85*old_profile+.15*lg(out.siglip2))
out["fixed_full_proxy_shift"]=expit(lg(out.reference)+.15*shift)
m={n:score(out,out[n]) for n in ("reference_profile","reference","incremental","fixed_full_component_swap","fixed_full_proxy_shift")}
res={"cv_proxy":cv,"cv_proxy_mean":mean,"selected_weight":w,"development":m,"inferred_historical_visual_score":old_visual_score,
     "development_delta_ci95":{n:ci(out,n,"reference") for n in ("incremental","fixed_full_component_swap","fixed_full_proxy_shift")}}
Path("anchored_st2_result.json").write_text(json.dumps(res,indent=2))
out.to_csv("anchored_st2_scored.csv",index=False)
print(json.dumps(res,indent=2),flush=True)

