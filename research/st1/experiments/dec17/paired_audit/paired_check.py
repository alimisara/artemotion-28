"""Paired ST1 comparison on identifiable Development images (no tuning)."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from research.data import emotion_rows,load_annotations,load_phase
from research.submission import validate_zip

def run(root, old, new, samples=10000):
    phase=load_phase(root,"st1","dev")
    dev=emotion_rows(load_annotations(root)).query("split=='val'").copy()
    dev=dev.rename(columns={"image_name":"true_image"})
    keys=["language","caption"]
    dev=dev.drop_duplicates(keys,keep=False)
    p=phase[phase.groupby(keys).id.transform("size").eq(2)].merge(
        dev[keys+["true_image","painting","emotion"]],on=keys,validate="many_to_one")
    p["real"]=p.image.eq(p.true_image)
    p=p[p.groupby(keys).real.transform("sum").eq(1)].sort_values(keys)
    true=p[p.real].reset_index(drop=True)
    decoy=p[~p.real].reset_index(drop=True)
    assert len(true)==len(decoy)==7946 and true[keys].equals(decoy[keys])
    records={}
    probs=[]
    L,lang=pd.factorize(true.language,sort=True)
    U,paint=pd.factorize(true.painting,sort=True)
    classes=pd.Index(sorted(true.emotion.unique()))
    y=classes.get_indexer(true.emotion)
    def matrix(pred):
        n=np.zeros((len(paint),len(lang),len(classes),len(classes)),dtype=np.uint16)
        np.add.at(n,(U,L,y,classes.get_indexer(pred)),1)
        return n
    def macro(c):
        gold=c.sum(-1)
        denom=gold+c.sum(-2)
        f=np.divide(2*np.diagonal(c,axis1=-2,axis2=-1),denom,
                    where=denom>0,out=np.zeros_like(denom,dtype=float))
        mask=gold>0
        l=mask.any(-1)
        vals=(f*mask).sum(-1)/np.maximum(mask.sum(-1),1)
        return (vals*l).sum(-1)/l.sum(-1)
    for name,path in [("older",old),("newer",new)]:
        validate_zip(path,"st1",phase)
        with ZipFile(path) as z:
            pred={m:pd.read_csv(z.open("predictions_"+m+".csv")).set_index("id").label
                  for m in ["text","multimodal"]}
        t=pred["text"].reindex(true.id).to_numpy()
        assert np.array_equal(t,pred["text"].reindex(decoy.id).to_numpy())
        a=pred["multimodal"].reindex(true.id).to_numpy()
        b=pred["multimodal"].reindex(decoy.id).to_numpy()
        ca=a==true.emotion.to_numpy()
        cb=b==true.emotion.to_numpy()
        wins=int((ca&~cb).sum())
        losses=int((~ca&cb).sum())
        mt,ma=matrix(t),matrix(a)
        probs.append((mt,ma))
        records[name]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),text_f1=macro(mt.sum(0)),
                           multimodal_f1=macro(ma.sum(0)),decoy_f1=macro(matrix(b).sum(0)),
                           real_only=wins,decoy_only=losses,p=binomtest(wins,wins+losses,.5,
                                                                    alternative="greater").pvalue)
    # Bootstrap all votes of a painting jointly, evaluating both models on identical resamples.
    mats=[m.reshape(len(paint),-1).astype(float) for pair in probs for m in pair]
    rng=np.random.default_rng(107)
    diffs=[]
    for i in range(0,samples,250):
        w=rng.multinomial(len(paint),np.full(len(paint),1/len(paint)),size=min(250,samples-i))
        f=[macro((w@m).reshape(len(w),len(lang),len(classes),len(classes))) for m in mats]
        diffs.append(np.stack([f[2]-f[0],f[3]-f[1],f[3]-f[2]],axis=1))
    return dict(n_pairs=len(true),n_paintings=len(paint),n_languages=len(lang),results=records,
                ci95=dict(zip(["new_vs_old_text","new_vs_old_multimodal","new_image_increment"],
                              np.quantile(np.concatenate(diffs),[.025,.975],axis=0).T.tolist())))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--old",type=Path,required=True)
    p.add_argument("--new",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.repo,a.old,a.new),indent=2))
