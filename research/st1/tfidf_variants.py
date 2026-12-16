"""Reproduce the December 15 ST1 NB+DINO and gated SigLIP2 alternatives."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize

from research.data import EMOTIONS, emotion_rows, load_annotations, load_phase, painting_folds
from research.metrics import st1_decoy_check, st1_scores
from research.st1.tfidf_dino_decoy_audit import audit
from research.submission import validate_zip, write_submission

LABELS = np.asarray(sorted(EMOTIONS))
SHIFTS = (-.30, -.16, -.08, 0., .08)
HEADS = ("sgd", "nb")


def normalize_text(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


class Corpus:
    def __init__(self, root):
        ann = emotion_rows(load_annotations(root))
        self.train = ann[ann.split.eq("train")].reset_index(drop=True)
        self.dev = ann[ann.split.eq("val")].reset_index(drop=True)
        self.phase = load_phase(root, "st1", "dev")
        self.language = pd.Index(sorted(self.train.language.unique()))
        self.names = ann[["image_name", "painting"]].drop_duplicates().set_index("image_name").painting
        self.y = pd.Index(LABELS).get_indexer(self.train.emotion)
        self.dy = pd.Index(LABELS).get_indexer(self.dev.emotion)
        self.li, self.ld, self.lp = [self.language.get_indexer(f.language)
                                    for f in (self.train, self.dev, self.phase)]
        if min(self.li.min(), self.ld.min(), self.lp.min()) < 0:
            raise ValueError("Expected known languages in the official Development split.")
        folds = painting_folds(self.train, 3, 42).set_index("painting").fold
        self.fold = self.train.painting.map(folds).to_numpy()
        self.holdouts = [np.flatnonzero(self.fold == k) for k in range(3)]
        self.fits = [np.flatnonzero(self.fold != k) for k in range(3)]
        for h, f in zip(self.holdouts, self.fits):
            assert not (set(self.train.painting.iloc[h]) & set(self.train.painting.iloc[f]))

    def scores(self, y, p, l):
        m = np.bincount(l*64+y*8+p, minlength=len(self.language)*64).reshape(-1, 8, 8)
        d = m.sum(1)+m.sum(2)
        present = m.sum(2)>0
        valid = present.any(1)
        diag = np.diagonal(m, axis1=1, axis2=2)*2
        fs = (np.divide(diag, d, out=np.zeros_like(d, dtype=float), where=d>0)*present).sum(1)
        return float((fs[valid]/present.sum(1)[valid]).mean())

    def cv(self, predictions):
        scores = [self.scores(self.y[i], predictions[i], self.li[i]) for i in self.holdouts]
        return float(np.mean(scores)), scores


class TextFeatures:
    def __init__(self, corpus):
        self.c = corpus
        strings = list(dict.fromkeys(map(normalize_text, pd.concat(
            [corpus.train.caption, corpus.dev.caption, corpus.phase.caption], ignore_index=True))))
        lookup = {s:i for i,s in enumerate(strings)}
        self.ti, self.di, self.pi = [
            np.array([lookup[normalize_text(s)] for s in f.caption])
            for f in (corpus.train, corpus.dev, corpus.phase)
        ]
        hv = [HashingVectorizer(analyzer="char", ngram_range=(2,5), n_features=2**19,
                               alternate_sign=False, norm=None, lowercase=False, dtype=np.float32),
              HashingVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b", ngram_range=(1,2),
                               n_features=2**18, alternate_sign=False, norm=None,
                               lowercase=False, dtype=np.float32)]
        # Fixed feature hashes contain no corpus statistics.
        self.raw = [v.transform(strings) for v in hv]

    def design(self, a, lang):
        x = sparse.csr_matrix((np.full(len(lang), .23, dtype=np.float32), (np.arange(len(lang)), lang)),
                              shape=(len(lang), len(self.c.language)))
        return sparse.hstack([a[0], a[1]*.85, x], format="csr")

    def fit(self, fit_rows, heldout, heads):
        c = self.c
        q = self.ti[heldout] if heldout is not None else np.r_[self.di,self.pi]
        lang = c.li[heldout] if heldout is not None else np.r_[c.ld,c.lp]
        xx, zz = [], []
        for raw in self.raw:
            fit = raw[self.ti[fit_rows]]
            tf = TfidfTransformer(sublinear_tf=True).fit(fit)
            xx.append(tf.transform(fit))
            zz.append(tf.transform(raw[q]))
        x = self.design(xx,c.li[fit_rows])
        z = self.design(zz,lang)
        del xx,zz
        y = c.y[fit_rows]
        tab = np.bincount(c.li[fit_rows]*8+y,minlength=len(c.language)*8).reshape(-1,8)+12
        prior = tab/tab.sum(1,keepdims=True)
        wl = (tab.sum(1)/tab.sum())**-.25
        w = prior[c.li[fit_rows],y]**-.55 * wl[c.li[fit_rows]]
        scores = {}
        if "sgd" in heads:
            fit = SGDClassifier(loss="log_loss",alpha=.000008,average=True,max_iter=10,tol=1e-4,
                                random_state=99)
            fit.fit(x,y,sample_weight=w/w.mean())
            scores["sgd"] = fit.decision_function(z).astype(np.float32)
        if "nb" in heads:
            # Complement likelihood: compare the normalized word/character
            # feature mass within a class to the pooled remaining classes.
            cnt = np.stack([np.asarray(x[y==k].sum(0)).ravel() for k in range(8)])
            total = cnt.sum(0)
            pg = (total+.1)/(total.sum()+.1*len(total))
            inside = (cnt+120.*pg[None,:]+.02)/(cnt.sum(1,keepdims=True)+120.+.02*len(total))
            outside = ((total[None,:]-cnt+120.*pg[None,:]+.02)
                       /(cnt.sum()-cnt.sum(1,keepdims=True)+120.+.02*len(total)))
            scores["nb"] = (z@(np.log(inside)-np.log(outside)).T).astype(np.float32)
        return scores, prior


class VisualBank:
    def __init__(self, filename, corpus):
        self.c = corpus
        with np.load(filename, allow_pickle=False) as z:
            self.keys = pd.Index(z["paintings"])
            f = z["features"].astype(np.float32)
        if not self.keys.is_unique or f.ndim != 2 or len(f) != len(self.keys) or not np.isfinite(f).all():
            raise ValueError(f"Invalid unique-painting feature bank: {filename}")
        self.features = normalize(f)
        self.train_ids = self.keys.get_indexer(corpus.train.painting)

    def residual(self, fit_rows, query_ids):
        fit_rows = fit_rows[self.train_ids[fit_rows]>=0]
        query_ids, inverse = np.unique(query_ids, return_inverse=True)
        count = np.bincount(self.train_ids[fit_rows]*8+self.c.y[fit_rows],
                            minlength=len(self.keys)*8).reshape(-1,8)
        use = count.sum(1)>0
        if use.sum()<12:
            raise ValueError("Visual fit requires at least 12 known training paintings.")
        x = self.features[use]
        tr = count[use]
        prior = tr.sum(0)/tr.sum()
        if not (prior>0).all():
            raise ValueError("Visual training folds must cover all eight classes.")
        tr = (tr+8*prior)/(tr.sum(1,keepdims=True)+8)
        z = np.log(tr)-np.log(prior)
        x = np.c_[x,np.ones(len(x),dtype=np.float32)*.2]
        beta = np.linalg.solve(x.T@x+np.eye(x.shape[1])*1.4,x.T@z)
        ux = self.features[np.maximum(query_ids,0)]
        rid = np.c_[ux,np.full(len(ux),.2,dtype=np.float32)]@beta
        sim = ux@self.features[use].T
        top = np.argpartition(sim,-12,axis=1)[:,-12:]
        v = np.exp((np.take_along_axis(sim,top,1)-1.)*18)
        nn = (tr[top]*v[:,:,None]).sum(1)/v.sum(1,keepdims=True)
        near = np.log(nn)-np.log(prior)
        return np.where(query_ids[:,None]>=0,.62*rid+.38*near,0).astype(np.float32)[inverse]

    def oof(self, mode):
        c = self.c
        ir = np.zeros((len(c.train),8),np.float32)
        dc = np.zeros_like(ir)
        for k,(i,f) in enumerate(zip(c.holdouts,c.fits)):
            h = self.train_ids[i]
            if mode == "nb":
                # Original NB control decoys use known DINO painting IDs.
                u = np.unique(h[h>=0])
                j = np.searchsorted(u,h)
                q = np.random.default_rng(330+k).integers(len(u)-1,size=len(h))
                d = u[q+(q>=j)]
            else:
                # Ensemble compares each bank on identical held-out decoy images.
                names = c.train.painting.iloc[i].to_numpy()
                u = np.unique(names)
                j = np.searchsorted(u,names)
                q = np.random.default_rng(900+k).integers(len(u)-1,size=len(h))
                d = self.keys.get_indexer(u[q+(q>=j)])
            ir[i], dc[i] = np.split(self.residual(f,np.r_[h,d]),2)
        return ir,dc

    def development(self, fit_rows):
        c = self.c
        names = c.dev.image_name.to_numpy()
        u = np.unique(names)
        j = pd.Index(u).get_indexer(names)
        q = np.random.default_rng(441).integers(len(u)-1,size=len(names))
        decoys = u[q+(q>=j)]
        p = np.r_[c.dev.painting.to_numpy(),c.names.reindex(decoys).to_numpy(),
                  c.names.reindex(c.phase.image).to_numpy()]
        return self.residual(fit_rows,self.keys.get_indexer(p))


def gate(x, name):
    if name == "flat":
        return np.ones(len(x),dtype=x.dtype)
    p = np.partition(x,-2,axis=1)
    return np.clip(1.4/(.9+(p[:,-1]-p[:,-2])),.25,1.5)


def fit_oof(c, text, heads):
    logits = {h:np.empty((len(c.train),8),np.float32) for h in heads}
    pri = np.empty((len(c.train),8),np.float32)
    for k,(i,f) in enumerate(zip(c.holdouts,c.fits)):
        scores,pr = text.fit(f,i,heads)
        for h in heads:
            logits[h][i] = scores[h]
        pri[i] = pr[c.li[i]]
        print(f"Train fold {k} complete",flush=True)
    norms = {h:float(np.std(a-a.mean(1,keepdims=True))) for h,a in logits.items()}
    return logits,pri,norms


def choose_text(c, oof, prior, norms, mode):
    grid = (1.,) if mode == "nb" else (0.,.125,.25,.40,.55,.70,1.)
    cand = []
    for w in grid:
        raw = oof["nb"]/norms["nb"] if mode=="nb" else (
            (1-w)*oof["sgd"]/norms["sgd"]+w*oof["nb"]/norms["nb"])
        for s in SHIFTS:
            v = raw+s*np.log(prior)
            score,folds = c.cv(v.argmax(1))
            cand.append((score,w,s,folds))
    _,w,s,folds = max(cand)
    raw = oof["nb"]/norms["nb"] if mode=="nb" else (
        (1-w)*oof["sgd"]/norms["sgd"]+w*oof["nb"]/norms["nb"])
    return raw+s*np.log(prior),w,s,folds


def choose_vision(c, text, banks, mode):
    f = tuple(banks)
    combinations = [(x,) for x in f] if mode=="nb" else [(x,) for x in f]+[f,f[:2],f[1:]]
    by_bank = {x:banks[x].oof(mode) for x in f}
    choices = []
    controls = []
    for combo in combinations:
        real = np.mean([by_bank[b][0] for b in combo],axis=0)
        decoy = np.mean([by_bank[b][1] for b in combo],axis=0)
        for g in ("flat",) if mode=="nb" else ("flat","uncertain"):
            gg = gate(text,g)[:,None]
            for s in ((.04,.08,.12,.18,.25,.35,.48,.62) if mode=="nb" else (.05,.1,.18,.28,.40,.58,.76)):
                r = (text+s*gg*real).argmax(1)
                d = (text+s*gg*decoy).argmax(1)
                a,ar = c.cv(r)
                b,bd = c.cv(d)
                rw = int(np.sum((r==c.y)&(d!=c.y)))
                dw = int(np.sum((r!=c.y)&(d==c.y)))
                p = float(binomtest(rw,rw+dw,alternative="greater").pvalue) if rw+dw else 1.
                # Retain the historical ordering of the two searches.
                key = (a,s,b,combo,g,ar,bd) if mode=="nb" else (a,b,s,combo,g,ar,bd)
                controls.append(key)
                if a>b and sum(x>y for x,y in zip(ar,bd))>=2 and (mode=="nb" or p<=.01):
                    choices.append(key)
    if not choices and mode!="nb":
        raise ValueError("No ensemble fusion passed the Train-only real/decoy checks.")
    chosen = max(choices or controls)
    _, a, b, combo,g,ar,bd = chosen
    return (a if mode=="nb" else b),combo,g,ar,bd


def report(root,c,out,mode,text,real,decoy,paired,phase_preds,params):
    n = len(c.dev)
    pred_text = text.argmax(1)
    result = {}
    for name,p in (("text",pred_text[:n]),("multimodal",real),("multimodal_synthetic_decoys",decoy)):
        table = st1_scores(c.dev.assign(label=LABELS[p]))
        assert np.isclose(c.scores(c.dy,p,c.ld),table["macro"]["macro_f1"])
        sw = table["by_language"].loc[lambda d:d.language=="Swahili","macro_f1"]
        result[name] = {**table["macro"],"swahili":float(sw.iloc[0]) if len(sw) else None}
    result["synthetic_decoy_test"] = st1_decoy_check(c.dy,real,decoy)
    result["train_holdout"] = params
    files = {"predictions_text.csv":c.phase[["id"]].assign(label=LABELS[pred_text[n:]]),
             "predictions_multimodal.csv":c.phase[["id"]].assign(label=LABELS[phase_preds])}
    target = out/f"ST1_Development_{mode}.zip"
    write_submission(target,"st1",c.phase,files)
    validate_zip(target,"st1",c.phase)
    assert files["predictions_text.csv"].assign(language=c.phase.language,caption=c.phase.caption
                                               ).groupby(["language","caption"]).label.nunique().max()==1
    result.update(keys=len(c.phase),phase_text_invariance=True)
    pa = pd.Index(c.dev.painting.unique()).get_indexer(c.dev.painting)
    groups = [np.flatnonzero(pa==k) for k in range(pa.max()+1)]
    rg = np.random.default_rng(paired)
    diffs = []
    for _ in range(600):
        i = np.concatenate([groups[k] for k in rg.integers(len(groups),size=len(groups))])
        mm = c.scores(c.dy[i],real[i],c.ld[i])
        diffs.append([mm-c.scores(c.dy[i],pred_text[i],c.ld[i]),mm-c.scores(c.dy[i],decoy[i],c.ld[i])])
    result["paired_painting_bootstrap_95"] = dict(zip(
        ("mm_minus_text","mm_minus_synthetic_decoy"),np.quantile(diffs,[.025,.975],axis=0).T.tolist()))
    result["official_unambiguous_decoy_subset"] = audit(root,target)
    (out/f"{mode}_metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)
    return result


def run(root, output, mode, embedding_paths):
    c = Corpus(root)
    heads = ("nb",) if mode=="nb" else HEADS
    text = TextFeatures(c)
    oof,prior,norms = fit_oof(c,text,heads)
    t,w,s,ft = choose_text(c,oof,prior,norms,mode)
    banks = {k:VisualBank(v,c) for k,v in embedding_paths.items()}
    sc,combo,g,fr,fd = choose_vision(c,t,banks,mode)
    all_rows = np.arange(len(c.train))
    scores,pr = text.fit(all_rows,None,heads)
    zz = scores["nb"]/norms["nb"] if mode=="nb" else (
        (1-w)*scores["sgd"]/norms["sgd"]+w*scores["nb"]/norms["nb"])
    zz = zz+s*np.log(pr[np.r_[c.ld,c.lp]])
    vv = np.mean([banks[k].development(all_rows) for k in combo],axis=0)
    gw = gate(zz,g)[:,None]
    n = len(c.dev)
    r = (zz[:n]+sc*gw[:n]*vv[:n]).argmax(1)
    d = (zz[:n]+sc*gw[:n]*vv[n:2*n]).argmax(1)
    m = (zz[n:]+sc*gw[n:]*vv[2*n:]).argmax(1)
    params = dict(fold_f1_text=ft,fold_f1_mm=fr,fold_f1_mm_decoy=fd,
                  image_scale=sc,nb_weight=w,shift=s,banks=combo,gate=g)
    return report(root,c,output,mode,zz,r,d,423 if mode=="nb" else 424,m,params)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--variant",choices=["nb","ensemble"],required=True)
    p.add_argument("--dino",type=Path,required=True)
    p.add_argument("--openclip",type=Path)
    p.add_argument("--siglip2",type=Path)
    args = p.parse_args()
    paths = {"dino":args.dino}
    if args.variant=="ensemble":
        if args.openclip is None or args.siglip2 is None:
            p.error("ensemble requires --openclip and --siglip2 as well as --dino")
        paths.update(openclip=args.openclip,siglip2=args.siglip2)
    args.out.mkdir(parents=True,exist_ok=True)
    run(args.root,args.out,args.variant,paths)


if __name__ == "__main__":
    main()
