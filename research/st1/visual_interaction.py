"""ST1: supervised caption-conditioned visual residuals on the existing text stack."""
from pathlib import Path
from zipfile import ZipFile
import argparse,json
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from research.st1.tfidf_variants import Corpus,VisualBank,LABELS
from research.st1.tfidf_dino_decoy_audit import audit
from research.st1.dec16_multiclass_stack import heads,predict,feature
from research.st1.dec16_language_calibration import bootstrap,decoy_eval
from research.metrics import st1_scores
from research.submission import write_submission,validate_zip

EPOCHS=(4,9,16)
MODES=("visual","interaction")

def anchor(c,source):
    """Recover the fixed December 16 histogram-stacked text logits."""
    feats,t,ns,nb=heads(c,source)
    oof=np.empty_like(t)
    for j,(hold,fit) in enumerate(zip(c.holdouts,c.fits)):
        oof[hold]=predict(c,feats,fit,feats[hold],"histogram")
        print("Reproduced stack Train fold",j,flush=True)
    sd=float(np.std(oof-oof.mean(1,keepdims=True)))
    n=len(c.dev)
    lang=np.r_[c.ld,c.lp]
    frames=pd.concat([c.dev,c.phase],ignore_index=True)
    with np.load(source/"ensemble"/"final_scores.npz",allow_pickle=False) as z:
        prior=z["pr"][lang]; h=z["f1"]/ns-.16*np.log(prior)
        zf=feature(z["f1"]/ns,z["f2"]/nb,prior,lang,frames,len(c.language))
    u=predict(c,feats,np.arange(len(c.train)),zf,"histogram")/sd
    return .55*t+.45*oof/sd, .55*h+.45*u

def select_pair_ids(c,bank):
    n=len(c.dev); names=c.dev.image_name.to_numpy(); keys=np.unique(names)
    j=pd.Index(keys).get_indexer(names)
    q=np.random.default_rng(441).integers(len(keys)-1,size=len(j))
    decoys=keys[q+(q>=j)]
    p=np.r_[c.dev.painting.to_numpy(),c.names.reindex(decoys).to_numpy(),
            c.names.reindex(c.phase.image).to_numpy()]
    return bank.keys.get_indexer(p)

class ImageResidual(nn.Module):
    def __init__(self,d,conditional):
        super().__init__()
        self.cond=conditional
        self.vision=nn.Linear(d,56,bias=False)
        self.image=nn.Linear(56,8,bias=False)
        if conditional:
            self.text=nn.Linear(8,56)
            self.mix=nn.Linear(56,8,bias=False)
        nn.init.normal_(self.image.weight,std=.013)
        if conditional:nn.init.normal_(self.mix.weight,std=.012)
    def forward(self,x,t):
        v=torch.tanh(self.vision(x))
        r=self.image(v)
        if self.cond:r=r+self.mix(v*torch.tanh(self.text(t)))
        return r-r.mean(1,keepdim=True)

def feature_proj(raw,train_ids):
    # PCA sees only official training paintings inside the current split.
    idx=np.unique(train_ids[train_ids>=0])
    z=PCA(n_components=min(112,len(idx)-1,raw.shape[1]),svd_solver="randomized",random_state=173)
    z.fit(raw[idx])
    f=z.transform(raw)
    f=np.clip(f/np.sqrt(z.explained_variance_[None,:]+.001),-6,6).astype(np.float32)
    return torch.from_numpy(np.vstack([f,np.zeros((1,f.shape[1]),np.float32)]))

def train_model(c,raw,train_ids,fit,train_text,q_ids,q_text,mode,seed,wanted):
    V=feature_proj(raw,train_ids[fit])
    keep=np.asarray(fit)[train_ids[fit]>=0]
    fs=torch.from_numpy(train_ids[keep])
    t=torch.from_numpy(train_text[keep].astype(np.float32))
    t=t-t.mean(1,keepdim=True)
    y=torch.from_numpy(c.y[keep])
    tab=np.bincount(c.li[keep]*8+c.y[keep],minlength=len(c.language)*8).reshape(-1,8)+15
    prior=tab/tab.sum(1,keepdims=True)
    weights=prior[c.li[keep],c.y[keep]]**-.34
    w=torch.from_numpy((weights/weights.mean()).astype(np.float32))
    q=torch.from_numpy(q_text.astype(np.float32)); q=q-q.mean(1,keepdim=True)
    qi=torch.from_numpy(q_ids)
    torch.manual_seed(seed)
    r=ImageResidual(V.shape[1], mode=="interaction")
    optim=torch.optim.AdamW(r.parameters(),lr=.004,weight_decay=.025)
    saved={}
    for ep in range(1,max(wanted)+1):
        r.train()
        for i in torch.randperm(len(keep)).split(1024):
            a=V[fs[i]]
            # Stochastic feature masking and a residual penalty limit reliance on images.
            a=F.dropout(a,p=.13,training=True)
            z=r(a,t[i])
            loss=(w[i]*F.cross_entropy(2.3*(t[i]+z),y[i],reduction="none")).mean()+.15*z.square().mean()
            optim.zero_grad(set_to_none=True);loss.backward();optim.step()
        if ep in wanted:
            r.eval()
            with torch.inference_mode():
                zz=torch.cat([r(V[qi[j:j+4096]],q[j:j+4096]) for j in range(0,len(q),4096)]).numpy()
            zz[q_ids<0]=0
            saved[ep]=zz
    return saved

def save_variant(root,c,out,name,text,vis,anchor_zip=None):
    n=len(c.dev)
    r=(text[:n]+vis[:n]).argmax(1)
    d=(text[:n]+vis[n:2*n]).argmax(1)
    m=(text[n:]+vis[2*n:]).argmax(1)
    t=text.argmax(1)
    preds={"predictions_text.csv":c.phase[["id"]].assign(label=LABELS[t[n:]]),
           "predictions_multimodal.csv":c.phase[["id"]].assign(label=LABELS[m])}
    z=out/f"ST1_Development_{name}.zip"
    write_submission(z,"st1",c.phase,preds);validate_zip(z,"st1",c.phase)
    assert preds["predictions_text.csv"].assign(language=c.phase.language,caption=c.phase.caption).groupby(["language","caption"]).label.nunique().max()==1
    if anchor_zip is not None:
        with ZipFile(anchor_zip) as a,ZipFile(z) as b:
            assert all(a.read(v)==b.read(v) for v in a.namelist()),"earlier .562993 baseline failed byte-identical CSV replay"
    what=st1_scores(c.dev.assign(label=LABELS[r]))
    ans={"text_f1":c.scores(c.dy,t[:n],c.ld),"multimodal_f1":what["macro"]["macro_f1"],
         "synthetic_decoy_f1":c.scores(c.dy,d,c.ld),
         "swahili_f1":float(what["by_language"].query("language=='Swahili'").macro_f1.iloc[0]),
         "audit":audit(root,z),"n_phase_ids":len(c.phase)}
    return ans,r

def run(root,source,dino,out,prior_zip):
    torch.set_num_threads(2)
    c=Corpus(root)
    bank=VisualBank(dino,c)
    with np.load(dino,allow_pickle=False) as b:
        raw=b["features"]
        if "patch_mean" in b:
            raw=np.column_stack((normalize(raw),normalize(b["patch_mean"])))
            modality="DINO CLS + mean patch representation"
        else:modality="DINO CLS representation"
    t,dev_text=anchor(c,source)
    rid,decoy_rid=bank.oof("nb")
    ros={m:{e:np.empty_like(t) for e in EPOCHS} for m in MODES}
    dos={m:{e:np.empty_like(t) for e in EPOCHS} for m in MODES}
    for k,(h,f) in enumerate(zip(c.holdouts,c.fits)):
        v=bank.train_ids[h]
        u=np.unique(v[v>=0]);j=np.searchsorted(u,v)
        q=np.random.default_rng(330+k).integers(len(u)-1,size=len(j))
        dec=u[q+(q>=j)]
        for mode in MODES:
            rs=train_model(c,raw,bank.train_ids,f,t,np.r_[v,dec],np.tile(t[h],(2,1)),mode,644+k,EPOCHS)
            for e,a in rs.items():ros[mode][e][h],dos[mode][e][h]=np.split(a,2)
            print("Fitted image residual",mode,"Train fold",k,flush=True)
    candidates=[]
    for m in MODES:
      for e in EPOCHS:
       for a in (.18,.30,.45,.60,.85,1.0):
        for b in (0.,.18,.36):
            rp=(t+b*rid+a*ros[m][e]).argmax(1);dp=(t+b*decoy_rid+a*dos[m][e]).argmax(1)
            s,fold=c.cv(rp); sd,_=c.cv(dp)
            p=decoy_eval(c,rp,dp)
            if p<.01 and s>sd:
                candidates.append((s,m,e,a,b,fold,sd,p))
    base_cv,base_fold=c.cv((t+.36*rid).argmax(1))
    if not candidates:
        raise RuntimeError("No visual candidate passed Train-only selection")
    # Top one per architecture; all finalized before seeing any Dev score.
    picked={m:max(p for p in candidates if p[1]==m) for m in MODES if any(p[1]==m for p in candidates)}
    chosen=max(picked.values())
    print("Train-only configurations frozen",json.dumps(picked),flush=True)
    all_train=np.arange(len(c.train))
    orig_ridge=bank.development(all_train)
    anchor_ans,base=save_variant(root,c,out,"anchor_check",dev_text,.36*orig_ridge,prior_zip)
    print("validated anchor",anchor_ans["multimodal_f1"],flush=True)
    q=select_pair_ids(c,bank)
    n=len(c.dev); rt=np.r_[dev_text[:n],dev_text]
    res={}
    for mode,(cv,_,e,sc,nr,fold,dc,p) in picked.items():
        z=train_model(c,raw,bank.train_ids,all_train,t,q,rt,mode,648,(e,))[e]
        a,r=save_variant(root,c,out,mode,dev_text,nr*orig_ridge+sc*z)
        a["paired_painting_diff_vs_anchor_ci95"]=bootstrap(c,r,base)
        a["train_only_selection"]=dict(cv=cv,folds=fold,epochs=e,neural_scale=sc,ridge_scale=nr,decoy_f1=dc,decoy_p=p)
        res[mode]=a
        print(mode,json.dumps(a),flush=True)
    j={"feature_kind":modality,"train_only_winner":chosen[1],"anchor_train_cv":base_cv,
       "anchor_train_folds":base_fold,"anchor":anchor_ans,"candidates":res}
    (out/"metrics.json").write_text(json.dumps(j,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for cmd in ("root","prior-artifacts","dino","out","anchor-zip"):
        p.add_argument("--"+cmd,type=Path,required=cmd!="anchor-zip")
    x=p.parse_args();x.out.mkdir(exist_ok=True,parents=True)
    run(x.root,x.prior_artifacts,x.dino,x.out,x.anchor_zip)
