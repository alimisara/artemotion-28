"""Reproduce the multilingual TF–IDF + DINOv2 ST1 Development run (CPU)."""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize

from research.data import EMOTIONS, emotion_rows, load_annotations, load_phase, painting_folds
from research.metrics import st1_decoy_check, st1_scores
from research.submission import validate_zip, write_submission


def run(root: Path, embeddings: Path, out: Path) -> dict:
    TRAIN=42
    ann=emotion_rows(load_annotations(root))
    train=ann[ann.split.eq('train')].reset_index(drop=True)
    dev=ann[ann.split.eq('val')].reset_index(drop=True)
    phase=load_phase(root, 'st1', 'dev')
    labels=sorted(EMOTIONS); languages=sorted(train.language.unique()); L=len(languages)
    Y=pd.Index(labels).get_indexer(train.emotion); DL=pd.Index(labels).get_indexer(dev.emotion)
    li=pd.Index(languages).get_indexer(train.language); ld=pd.Index(languages).get_indexer(dev.language)
    lp=pd.Index(languages).get_indexer(phase.language)
    f=painting_folds(train,3,TRAIN)
    fid=train.painting.map(f.set_index('painting').fold).to_numpy()
    # use a fast metric cross-checked against the contest's published baseline
    def macro(y,p,l):
        m=np.bincount(l*64+y*8+p,minlength=L*64).reshape(L,8,8); d=m.sum(1)+m.sum(2)
        present=m.sum(2)>0; valid=present.any(1); diag=np.diagonal(m,axis1=1,axis2=2)*2
        fs=(np.divide(diag,d,out=np.zeros_like(d,dtype=float),where=d>0)*present).sum(1)
        return (fs[valid]/present.sum(1)[valid]).mean()
    def pnorm(txt):
        return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC',txt).casefold()).strip()
    texts=list(dict.fromkeys(map(pnorm,pd.concat([train.caption,dev.caption,phase.caption],ignore_index=True))))
    maptext={s:i for i,s in enumerate(texts)}
    getix=lambda f: np.array([maptext[pnorm(x)] for x in f.caption])
    ti,di,pi=map(getix,(train,dev,phase))
    print('rows',len(train),len(dev),len(phase),'unique texts',len(texts),'fold',np.bincount(fid),flush=True)
    # Fixed hash functions have no corpus statistics. IDF is fit within each fold only.
    hv=[HashingVectorizer(analyzer='char',ngram_range=(2,5),n_features=2**19,alternate_sign=False,norm=None,lowercase=False,dtype=np.float32),
        HashingVectorizer(analyzer='word',token_pattern=r'(?u)\b\w+\b',ngram_range=(1,2),n_features=2**18,alternate_sign=False,norm=None,lowercase=False,dtype=np.float32)]
    raw = [vectorizer.transform(texts) for vectorizer in hv]

    def xf(aa,bb):
        xx=[]; zz=[]
        for j,z in enumerate(raw):
            tf=TfidfTransformer(sublinear_tf=True).fit(z[aa])
            xx.append(tf.transform(z[aa])); zz.append(tf.transform(z[bb]))
        return xx,zz
    def getw(i,p):
        tab=np.bincount(li[i]*8+Y[i],minlength=L*8).reshape(L,8)+12
        pr=tab/tab.sum(1,keepdims=True)
        wl=(tab.sum(1)/tab.sum())**-.25
        w=pr[li[i],Y[i]]**-p*wl[li[i]]
        return w/w.mean(),pr
    def design(xx,lang):
        lx=sparse.csr_matrix((np.full(len(lang),.23,dtype=np.float32),(np.arange(len(lang)),lang)),shape=(len(lang),L))
        return sparse.hstack([xx[0],xx[1]*.85,lx],format="csr")
    def models(i, ii, lj, params):
        sx, tx = xf(ti[i], ii)
        x, z = design(sx, li[i]), design(tx, lj)
        del sx, tx
        result = {}
        for name, alpha, balance in params:
            w, pr = getw(i, balance)
            # Fixed ten-pass budget from the reference run; no Dev early stopping.
            estimator = SGDClassifier(
                loss="log_loss", alpha=alpha, average=True, max_iter=10,
                tol=1e-4, random_state=99,
            )
            estimator.fit(x, Y[i], sample_weight=w)
            result[(name, alpha, balance)] = (estimator.decision_function(z).astype(np.float32), pr)
        return result

    # Multimodal residual. Image distribution source sees only training paintings 
    # and class labels; it never uses other Dev captions, including their labels.
    with np.load(embeddings, allow_pickle=False) as vision:
        vp = pd.Index(vision["paintings"])
        feature_matrix = vision["features"].astype(np.float32)
    if not vp.is_unique or feature_matrix.shape != (len(vp), 384) or not np.isfinite(feature_matrix).all():
        raise ValueError("Expected unique painting keys and finite DINOv2 ViT-S/14 pooled vectors (384 dims).")
    features = normalize(feature_matrix)
    ip=train.painting.map(pd.Series(np.arange(len(vp)),index=vp)).fillna(-1).astype(int).to_numpy()
    names=ann[['image_name','painting']].drop_duplicates().set_index('image_name').painting
    def image_idx(name):
        return vp.get_indexer(name.map(names).fillna(''))
    vid=image_idx(dev.image_name); pid=image_idx(phase.image)
    realname = np.asarray(dev.image_name)
    unique = np.unique(realname)
    def decoys(name,seed):
        i=pd.Index(unique).get_indexer(name)
        rg=np.random.default_rng(seed); j=rg.integers(0,len(unique)-1,len(i))
        return unique[j+(j>=i)]
    vdev_dec=image_idx(pd.Series(decoys(realname,441)))
    def imodel(i,u):
        i=i[ip[i]>=0]; u=np.asarray(u)
        idx=np.bincount(ip[i]*8+Y[i],minlength=len(vp)*8).reshape(-1,8)
        use=idx.sum(1)>0; xx=features[use]; tr=idx[use]; pri=tr.sum(0)/tr.sum()
        # Ridge model fitting log label ratios (weighted with shrinkage).
        tr=(tr+8*pri)/(tr.sum(1,keepdims=True)+8)
        z=np.log(tr)-np.log(pri)
        xx=np.c_[xx,np.ones(len(xx),dtype=np.float32)*.2]
        beta=np.linalg.solve(xx.T@xx+np.eye(xx.shape[1])*1.4,xx.T@z)
        uv=np.maximum(u,0); uxx=features[uv]
        rid=np.c_[uxx,np.full(len(uxx),.2,dtype=np.float32)]@beta
        sim=uxx@features[use].T
        top=np.argpartition(sim,-12,axis=1)[:,-12:]
        vv=np.exp((np.take_along_axis(sim,top,1)-1.)*18)
        pp=(tr[top]*vv[:,:,None]).sum(1)/vv.sum(1,keepdims=True)
        near=np.log(pp)-np.log(pri)
        return np.where(u[:,None]>=0,.62*rid+.38*near,0).astype(np.float32)

    PARAM=[('fast',.000008,.55)]
    oof={p:np.zeros((len(train),8),np.float32) for p in PARAM}
    priors={p:np.zeros((len(train),8),np.float32) for p in PARAM}
    io=np.zeros((len(train),8),np.float32); ido=np.zeros_like(io)
    for fold in range(3):
        test=np.flatnonzero(fid==fold); fit=np.flatnonzero(fid!=fold)
        assert not (set(train.painting.iloc[test]) & set(train.painting.iloc[fit]))
        pr = models(fit, ti[test], li[test], PARAM)
        test_img = ip[test]
        opts = np.unique(test_img[test_img >= 0])
        rg = np.random.default_rng(330 + fold)
        jj = np.searchsorted(opts, test_img)
        oo = rg.integers(len(opts) - 1, size=len(test))
        dec = opts[oo + (oo >= jj)]
        # Calculate a visual distribution once for each painting in the fold.
        up, inverse = np.unique(np.r_[test_img, dec], return_inverse=True)
        values = imodel(fit, up)[inverse]
        for p in PARAM:
            oof[p][test] = pr[p][0]
            priors[p][test] = pr[p][1][li[test]]
        io[test], ido[test] = values[:len(test)], values[len(test):]
        print("Completed Train fold", fold, flush=True)

    def mstd(x):
        return float(np.std(x-x.mean(1,keepdims=True)))
    sc={p:mstd(oof[p]) for p in PARAM}
    col=[oof[p]/sc[p] for p in PARAM]
    configs=[(str(k),(k,)) for k in range(len(PARAM))]
    def text_score(w,shift):
        return np.mean([col[j] for j in w],axis=0)+shift*np.log(priors[PARAM[0]])
    todo=[]
    for name,w in configs:
        for shift in [-.30,-.16,-.08,0.,.08]:
            t=text_score(w,shift)
            score=macro(Y,t.argmax(1),li)
            fs=[macro(Y[fid==k],t[fid==k].argmax(1),li[fid==k]) for k in range(3)]
            todo.append((np.mean(fs),name,w,shift,score,fs))
    todo.sort(reverse=True); base,name,w,shift,to,folds=todo[0]; t=text_score(w,shift)
    print('Top text OOF',todo[:8],flush=True)
    image_stats=[]
    for s in [0,.04,.08,.12,.18,.25,.35,.48,.62]:
        r=(t+s*io).argmax(1); d=(t+s*ido).argmax(1)
        fr=[macro(Y[fid==k],r[fid==k],li[fid==k]) for k in range(3)]
        fd=[macro(Y[fid==k],d[fid==k],li[fid==k]) for k in range(3)]
        image_stats.append((np.mean(fr),s,np.mean(fd),fr,fd))
    print('Fusion OOF', image_stats, flush=True)
    eligible=[x for x in image_stats if x[1]>0 and x[0]>x[2] and sum(a>b for a,b in zip(x[3],x[4]))>=2]
    mfold,scale,mdc,mfs,dfs=max(eligible) if eligible else max(image_stats[1:])
    print('selected weights',name,w,shift,scale,flush=True)
    i=np.arange(len(train))
    pred=models(i,np.r_[di,pi],np.r_[ld,lp], [PARAM[j] for j in w])
    pr=np.log(pred[PARAM[w[0]]][1])
    ts=np.mean([pred[PARAM[j]][0]/sc[PARAM[j]] for j in w],axis=0)+shift*pr[np.r_[ld,lp]]
    up,iz=np.unique(np.r_[vid,vdev_dec,pid],return_inverse=True)
    zz=imodel(i,up)[iz]
    n=len(dev); tm=ts[:n].argmax(1); mr=(ts[:n]+scale*zz[:n]).argmax(1); mm=(ts[:n]+scale*zz[n:2*n]).argmax(1)
    P=np.asarray(labels); metrics={}
    for name,r in [('text',tm),('multimodal',mr),('multimodal_synthetic_decoys',mm)]:
        scr=st1_scores(dev.assign(label=P[r])); scr['by_language'].to_csv(out/f'{name}.csv',index=False)
        score=macro(DL,r,ld); assert np.isclose(score,scr['macro']['macro_f1'])
        metrics[name]={**scr['macro'],'swahili':float(scr['by_language'].loc[scr['by_language'].language=='Swahili','macro_f1'].iloc[0])}
    metrics['synthetic_decoy_test']=st1_decoy_check(DL,mr,mm)
    metrics['train_holdout']={'fold_f1_text':folds,'fold_f1_mm':mfs,'fold_f1_mm_decoy':dfs,'image_scale':scale,'weights':list(w),'shift':shift}
    tt=ts[n:].argmax(1); mt=(ts[n:]+scale*zz[2*n:]).argmax(1); metrics['keys']=len(phase)
    outzip=out/'ST1_Development_TFIDF_DINOv2.zip'
    files={'predictions_text.csv':phase[['id']].assign(label=P[tt]),'predictions_multimodal.csv':phase[['id']].assign(label=P[mt])}
    write_submission(outzip,'st1',phase,files); validate_zip(outzip,'st1',phase)
    assert files['predictions_text.csv'].assign(language=phase.language,caption=phase.caption).groupby(['language','caption']).label.nunique().max()==1
    metrics['phase_text_invariance']=True
    # Paired painting-block bootstrap of the multimodal contribution on Dev
    pa=pd.Index(dev.painting.unique()).get_indexer(dev.painting); K=pa.max()+1
    rg=np.random.default_rng(423)
    ix=[np.flatnonzero(pa==k) for k in range(K)]; ds=[]; dd=[]
    for _ in range(600):
        sal=np.concatenate([ix[k] for k in rg.integers(K,size=K)])
        ds.append(macro(DL[sal],mr[sal],ld[sal])-macro(DL[sal],tm[sal],ld[sal]))
        dd.append(macro(DL[sal],mr[sal],ld[sal])-macro(DL[sal],mm[sal],ld[sal]))
    metrics['paired_painting_bootstrap_95']={'mm_minus_text':np.quantile(ds,[.025,.975]).tolist(),'mm_minus_synthetic_decoy':np.quantile(dd,[.025,.975]).tolist()}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."),
                        help="official data checkout (default: current directory)")
    parser.add_argument("--embeddings", type=Path, required=True,
                        help="NPZ built by research.st1.encode_tfidf_dino")
    parser.add_argument("--out", type=Path, required=True,
                        help="directory for local predictions, scores and submission ZIP")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = run(args.root, args.embeddings, args.out)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
