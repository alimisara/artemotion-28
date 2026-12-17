"""Multiclass calibration stack, Train-only over existing lexical score heads."""
from pathlib import Path
import argparse,json
from zipfile import ZipFile
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from research.st1.tfidf_variants import Corpus,VisualBank,LABELS
from research.st1.tfidf_dino_decoy_audit import audit
from research.metrics import st1_scores
from research.submission import validate_zip,write_submission
from .dec16_language_calibration import bootstrap,decoy_eval

def moments(frame):
    a=frame.caption.astype(str).to_numpy()
    return np.array([(np.log1p(len(x)),np.log1p(len(x.split()))) for x in a],np.float32)

def feature(v,w,p,l,df,languages):
    a,b=v-v.mean(1,keepdims=True),w-w.mean(1,keepdims=True)
    ma=np.partition(a,-2,axis=1);mb=np.partition(b,-2,axis=1)
    ga=ma[:,-1]-ma[:,-2];gb=mb[:,-1]-mb[:,-2]
    n=a.shape[0]
    return np.column_stack((l,a,b,a*a,b*b,a*b,np.log(p),ga,gb,moments(df)))

def heads(c,source):
    s=np.empty((len(c.train),8),np.float32);b=np.empty_like(s);p=np.empty_like(s)
    for k,i in enumerate(c.holdouts):
        with np.load(source/"fast"/f"fold{k}.npz",allow_pickle=False) as a:
            s[i]=a["s0"];p[i]=a["p0"][c.li[i]]
        with np.load(source/"nb"/f"fold{k}.npz",allow_pickle=False) as a:
            b[i]=a["s0"]
    ns=float(np.std(s-s.mean(1,keepdims=True))); nb=float(np.std(b-b.mean(1,keepdims=True)))
    t=s/ns-.16*np.log(p)
    return feature(s/ns,b/nb,p,c.li,c.train,len(c.language)),t,ns,nb

def predict(c,x,fit,wanted,reg):
    n=len(c.language); y=c.y[fit]; li=c.li[fit]
    table=np.bincount(li*8+y,minlength=n*8).reshape(n,8)+15
    prior=table/table.sum(1,keepdims=True)
    weight=prior[li,y]**-.53
    weight=weight/weight.mean()
    if reg=="multinomial":
        def prep(a):
            return np.column_stack((np.eye(n,dtype=np.float32)[a[:,0].astype(int)],a[:,1:]))
        xf=prep(x[fit]); xq=prep(wanted)
        h=StandardScaler().fit(xf)
        f=LogisticRegression(C=.27,max_iter=90,tol=1e-5).fit(h.transform(xf),y,sample_weight=weight)
        m=f.decision_function(h.transform(xq))
    else:
        f=HistGradientBoostingClassifier(max_iter=42,max_leaf_nodes=13,min_samples_leaf=160,
               learning_rate=.13,early_stopping=False,l2_regularization=1.3,
               categorical_features=[0],random_state=82).fit(x[fit],y,sample_weight=weight)
        m=np.log(np.maximum(f.predict_proba(wanted),1e-8))
    return m.astype(np.float32)

def run(root,source,dino,out):
    c=Corpus(root)
    x,t,ns,nb=heads(c,source)
    bank=VisualBank(dino,c); vi,vd=bank.oof("nb")
    patterns={}
    for kind in ("multinomial","histogram"):
        oof=np.empty_like(t)
        for j,(hold,fit) in enumerate(zip(c.holdouts,c.fits)):
            oof[hold]=predict(c,x,fit,x[hold],kind)
            print(kind,"fold",j,flush=True)
        sd=float(np.std(oof-oof.mean(1,keepdims=True)))
        u=oof/sd
        patterns[kind]=(u,sd)
    # Choose blend and MM scale only on Train cross-fitted predictions.
    grid=[]
    for kind,(u,sd) in patterns.items():
      for w in (.12,.28,.45,.65,1.):
        h=(1-w)*t+w*u
        for sc in (.15,.25,.36,.50):
            ra=(h+sc*vi).argmax(1); da=(h+sc*vd).argmax(1)
            fit,fs=c.cv(ra); dec,_=c.cv(da)
            p=decoy_eval(c,ra,da)
            if p<.01 and fit>dec:
                grid.append((fit,kind,w,sc,dec,fs,p))
    ref_title=c.cv((t+.25*vi).argmax(1))
    score,kind,w,sc,dc,fs,p=max(grid)
    print("Train-only fixed",score,kind,w,sc,"base",ref_title,flush=True)
    n=len(c.dev); lang=np.r_[c.ld,c.lp]
    import pandas as pd
    frames=pd.concat([c.dev,c.phase],ignore_index=True)
    with np.load(source/"ensemble"/"final_scores.npz",allow_pickle=False) as z:
        prior=z["pr"][lang]; h=z["f1"]/ns-.16*np.log(prior)
        zf=feature(z["f1"]/ns,z["f2"]/nb,prior,lang,frames,len(c.language))
    fi=np.arange(len(c.train)); img=bank.development(fi)
    u=predict(c,x,fi,zf,kind)/patterns[kind][1]
    z=(1-w)*h+w*u
    a=(z[:n]+sc*img[:n]).argmax(1); b=(z[:n]+sc*img[n:2*n]).argmax(1)
    base=(h[:n]+.25*img[:n]).argmax(1)
    mm=(z[n:]+sc*img[2*n:]).argmax(1);tt=z.argmax(1)
    fi={"predictions_text.csv":c.phase[["id"]].assign(label=LABELS[tt[n:]]),
        "predictions_multimodal.csv":c.phase[["id"]].assign(label=LABELS[mm])}
    dest=out/"ST1_Development_multiclass_stack.zip"
    write_submission(dest,"st1",c.phase,fi);validate_zip(dest,"st1",c.phase)
    assert fi["predictions_text.csv"].assign(language=c.phase.language,caption=c.phase.caption).groupby(["language","caption"]).label.nunique().max()==1
    ans={"chosen_on_train":{"cv":score,"text_stack":kind,"blend":w,"image_scale":sc,
                            "fold_cv":fs,"decoy_cv":dc,"decoy_p_train":p,"reference_cv":ref_title},
         "dev_f1_text":c.scores(c.dy,tt[:n],c.ld),"dev_f1_mm":c.scores(c.dy,a,c.ld),
         "dev_f1_mm_synthetic_decoys":c.scores(c.dy,b,c.ld),"dev_f1_published":c.scores(c.dy,base,c.ld),
         "paired_painting_ci95_mm_minus_published":bootstrap(c,a,base),
         "swahili_mm_f1":float(st1_scores(c.dev.assign(label=LABELS[a]))["by_language"].query("language=='Swahili'").macro_f1.iloc[0]),
         "official_decoy_audit":audit(root,dest)}
    (out/"stack_metrics.json").write_text(json.dumps(ans,indent=2)+"\n")
    print(json.dumps(ans,indent=2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("root","prior-artifacts","dino","out"):p.add_argument("--"+a,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    run(a.root,a.prior_artifacts,a.dino,a.out)
