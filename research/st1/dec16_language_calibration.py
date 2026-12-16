"""Compare language-conditioned visual residuals and label calibration for ST1."""
from pathlib import Path
import argparse, json
from zipfile import ZipFile
import numpy as np, pandas as pd
from scipy.stats import binomtest
from research.st1.tfidf_variants import Corpus, VisualBank, LABELS
from research.st1.tfidf_dino_decoy_audit import audit
from research.metrics import st1_scores
from research.submission import write_submission,validate_zip

def text_oof(c, source):
    ret=np.zeros((len(c.train),8),np.float32)
    for k,i in enumerate(c.holdouts):
        with np.load(source/"fast"/f"fold{k}.npz",allow_pickle=False) as z:
            ret[i]=z["s0"]
    norm=np.std(ret-ret.mean(1,keepdims=True))
    norm=float(norm)
    raw=ret/norm
    for k,i in enumerate(c.holdouts):
        with np.load(source/"fast"/f"fold{k}.npz",allow_pickle=False) as z:
            p=z["p0"][c.li[i]].astype(np.float32)
            raw[i]=raw[i]-.16*np.log(p)
    return raw,norm

def visual_conditioned(c,bank,fit,query,lang):
    """Learn a small per-language correction beyond the pooled image prior."""
    x=bank.features
    b=len(bank.keys)
    ids=bank.train_ids[fit]
    c0=fit[ids>=0]; ids=ids[ids>=0]
    l=c.li[c0]; y=c.y[c0]; n_lang=len(c.language)
    counts=np.bincount((l*b+ids)*8+y,minlength=n_lang*b*8).reshape(n_lang,b,8)
    counts_pool=counts.sum(0)
    prior=(counts_pool.sum(0)+1)/(counts_pool.sum()+8)
    epool=(counts_pool+8*prior)/(counts_pool.sum(1,keepdims=True)+8)
    query=np.asarray(query)
    coeff=np.zeros((len(query),8),np.float32)
    I=np.eye(x.shape[1],dtype=np.float32)
    for code,cc in enumerate(counts):
        jj=np.flatnonzero((lang==code)&(query>=0))
        if not len(jj): continue
        total=cc.sum(1); use=total>0
        if use.sum()<16:continue
        # Remove expected artist-level shift; model what differs for this
        # language relative to the shared painting prediction and class prior.
        p_local=(cc.sum(0)+24*prior)/(cc.sum()+24)
        base=epool[use]*p_local/prior
        base=base/base.sum(1,keepdims=True)
        posterior=(cc[use]+5*base)/(total[use,None]+5)
        target=(np.log(posterior)-np.log(base)).astype(np.float32)
        weights=np.sqrt(total[use]/(total[use]+5)).astype(np.float32)
        xx=x[use]*weights[:,None]
        beta=np.linalg.solve(xx.T@xx+1.10*I,xx.T@(target*weights[:,None]))
        unique,which=np.unique(query[jj],return_inverse=True)
        coeff[jj]=(x[unique]@beta)[which]
    return coeff

def conditional_oof(c,bank):
    r=np.empty((len(c.train),8),np.float32); d=np.empty_like(r)
    for k,(i,fit) in enumerate(zip(c.holdouts,c.fits)):
        vi=bank.train_ids[i]
        # Exactly the same per-fold masks as the published DINOv2 baseline.
        u=np.unique(vi[vi>=0]); j=np.searchsorted(u,vi)
        q=np.random.default_rng(330+k).integers(len(u)-1,size=len(j))
        fake=u[q+(q>=j)]
        r[i],d[i]=np.split(visual_conditioned(c,bank,fit,np.r_[vi,fake],np.tile(c.li[i],2)),2)
        print("language residual Train fold",k,flush=True)
    return r,d

def tune_cal(s,y,l,sizes):
    """Tune an additive F1 calibration. One reasonable grid, no Dev access."""
    lang=len(sizes)
    def loss(p,ids):
        z=np.bincount(ids*64+y*8+p,minlength=lang*64).reshape(lang,8,8)
        den=z.sum(1)+z.sum(2); mask=z.sum(2)>0
        f=np.divide(2*np.diagonal(z,axis1=1,axis2=2),den,out=np.zeros_like(den,dtype=float),where=den>0)
        good=mask.any(1)
        return (np.sum(f[good]*mask[good],1)/np.sum(mask[good],1)).mean()
    grid=np.array([0,.025,-.025,.05,-.05,.10,-.10,.16,-.16,.24,-.24,.34,-.34],np.float32)
    b=np.zeros(8,np.float32)
    t=s.copy()
    for _ in range(2):
      for j in range(8):
        t[:,j]=s[:,j]
        other=t.copy();other[:,j]=-np.inf
        best=other.argmax(1); mx=other.max(1)
        can = [(float(loss(np.where(t[:,j]+q>=mx,j,best),l))-.016*float(q)**2,-abs(float(q)),float(q)) for q in grid]
        b[j]=max(can)[2];t[:,j]+=b[j]
    delta=np.zeros((lang,8),np.float32)
    for code in range(lang):
        q=np.flatnonzero(l==code)
        if not len(q):continue
        yy=y[q]; a=t[q].copy(); base=a.copy()
        for j in range(8):
            others=a.copy();others[:,j]=-np.inf
            best=others.argmax(1);mx=others.max(1)
            def f(z):
                cnt=np.bincount(yy*8+np.where(base[:,j]+z>=mx,j,best),minlength=64).reshape(8,8)
                support=cnt.sum(1)>0
                d=cnt.sum(1)+cnt.sum(0)
                return np.mean(2*np.diag(cnt)[support]/d[support])-.055*float(z)**2
            delta[code,j]=max((float(f(z)),-abs(float(z)),float(z)) for z in grid if abs(z)<=.24)[2]
            a[:,j]=base[:,j]+delta[code,j]
    return b,delta

def calibration(c,z):
    o=np.zeros_like(z)
    for k,(i,f) in enumerate(zip(c.holdouts,c.fits)):
        b,d=tune_cal(z[f],c.y[f],c.li[f],c.language)
        o[i]=b+d[c.li[i]]
        print("calibration Train fold",k,flush=True)
    return o

def decoy_eval(c,real,fake):
    a=real==c.y;b=fake==c.y
    w=int(np.sum(a&~b));l=int(np.sum(b&~a))
    return float(binomtest(w,w+l,alternative="greater").pvalue) if w+l else 1.

def bootstrap(c,a,b):
    p=pd.Index(c.dev.painting.unique()).get_indexer(c.dev.painting)
    arr=[np.flatnonzero(p==j) for j in range(p.max()+1)]
    rg=np.random.default_rng(1642);scores=[]
    for _ in range(650):
        q=np.concatenate([arr[z] for z in rg.integers(len(arr),size=len(arr))])
        scores.append(c.scores(c.dy[q],a[q],c.ld[q])-c.scores(c.dy[q],b[q],c.ld[q]))
    return np.quantile(scores,[.025,.975]).tolist()

def run(root,source,features,out):
    c=Corpus(root)
    to,norm=text_oof(c,source)
    bank=VisualBank(features,c)
    io,ido=bank.oof("nb")
    ro=to+.25*io;rd=to+.25*ido
    lo,ld=conditional_oof(c,bank)
    text_bias=calibration(c,to)
    mm_bias=calibration(c,ro)
    records=[]
    for name, bs, ls in (("published",(0.,),(0.,)),("calibration",(.35,.65,1.),(0.,)),
                          ("language_vision",(0.,),(.08,.18,.32,.50,.80)),
                          ("combined",(.35,.65,1.),(.08,.18,.32,.50,.80))):
      for ba in bs:
        for la in ls:
            a=(ro+ba*mm_bias+la*lo).argmax(1)
            b=(rd+ba*mm_bias+la*ld).argmax(1)
            aa,fa=c.cv(a); bb,fb=c.cv(b)
            records.append(dict(name=name,bias=ba,language_scale=la,cv=aa,cv_decoy=bb,
                                fold=fa,fold_decoy=fb,decoy_p=decoy_eval(c,a,b)))
    refs={k:max((r for r in records if r["name"]==k and r["decoy_p"]<.01),key=lambda r:r["cv"])
          for k in ("published","calibration","language_vision","combined")}
    print("Train-only choices",json.dumps(refs),flush=True)
    # Configuration chosen before this point without using Development gold.
    with np.load(source/"ensemble"/"final_scores.npz",allow_pickle=False) as f:
        lang=np.r_[c.ld,c.lp]
        text=f["f1"]/norm-.16*np.log(f["pr"][lang])
    n=len(c.dev); all_train=np.arange(len(c.train))
    iv=bank.development(all_train)
    names=c.dev.image_name.to_numpy(); options=np.unique(names)
    j=pd.Index(options).get_indexer(names)
    q=np.random.default_rng(441).integers(len(options)-1,size=len(j))
    dn=options[q+(q>=j)]
    p=np.r_[c.dev.painting.to_numpy(),c.names.reindex(dn).to_numpy(),c.names.reindex(c.phase.image).to_numpy()]
    vv=visual_conditioned(c,bank,all_train,bank.keys.get_indexer(p),np.r_[c.ld,c.ld,c.lp])
    # Refit only the selected calibration, using all cross-fitted Train labels.
    b,d=tune_cal(ro,c.y,c.li,c.language)
    btext,dtext=tune_cal(to,c.y,c.li,c.language)
    results={}; preds={}
    for name,r in refs.items():
        ba=r["bias"]; la=r["language_scale"]
        z=text+ba*(b+d[lang])
        t=text+ba*(btext+dtext[lang])
        real=(z[:n]+.25*iv[:n]+la*vv[:n]).argmax(1)
        fake=(z[:n]+.25*iv[n:2*n]+la*vv[n:2*n]).argmax(1)
        mm=(z[n:]+.25*iv[2*n:]+la*vv[2*n:]).argmax(1)
        pt=t.argmax(1)
        names=("text","multimodal","multimodal_synthetic_decoys")
        scores={}
        for k,x in zip(names,(pt[:n],real,fake)):
            st=st1_scores(c.dev.assign(label=LABELS[x]))
            assert np.isclose(c.scores(c.dy,x,c.ld),st["macro"]["macro_f1"])
            sw=st["by_language"].loc[lambda f:f.language=="Swahili","macro_f1"]
            scores[k]={**st["macro"], "swahili":float(sw.iloc[0])}
        files={"predictions_text.csv":c.phase[["id"]].assign(label=LABELS[pt[n:]]),
               "predictions_multimodal.csv":c.phase[["id"]].assign(label=LABELS[mm])}
        dest=out/f"ST1_Development_{name}.zip"
        write_submission(dest,"st1",c.phase,files);validate_zip(dest,"st1",c.phase)
        results[name]={"train_only_selection":r,"development":scores,
                       "official_decoy_audit":audit(root,dest)}
        preds[name]=(real,pt[:n],dest)
        if name=="published":
            reference=source/"fast"/"ST1_Development_TFIDF_DINOv2.zip"
            if reference.is_file():
                with ZipFile(reference) as a, ZipFile(dest) as b0:
                    assert all(a.read(nm)==b0.read(nm) for nm in a.namelist()), "reference labels did not reproduce"
        else:
            results[name]["paired_painting_delta_vs_published_ci95"]=bootstrap(c,real,preds["published"][0])
        print(name, json.dumps(results[name]),flush=True)
    top=max((r for k,r in refs.items() if k!="published"),key=lambda r:r["cv"])
    ans={"chosen_train_only":top["name"],"variants":results,"phase_ids":len(c.phase),"development_labels":n}
    (out/"metrics.json").write_text(json.dumps(ans,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--prior-artifacts",type=Path,required=True)
    p.add_argument("--dino",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    run(a.root,a.prior_artifacts,a.dino,a.out)
