"""Focused DINOv2–SigLIP2 residual-kernel complementarity test for ArtEmotion-28 ST2."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
HERE=Path(__file__).resolve().parent
# A public checkout uses the established neighbouring reproduce package; local
# fallbacks let the same runner operate from the original experiment workspace.
for candidate in (HERE.parent/'reproduce',Path.cwd()/'st2dec15night'):
    if (candidate/'kernel_regression.py').is_file():
        sys.path.insert(0,str(candidate))
        break
import kernel_regression as r
from kernel_regression import tr,dev,folds,subset,score,ci,lg,anchor,oof,panel,encode,fit_model,grouped,simulate,KEYS,TARGET,SCENARIO,allg,items,xi,L
K=KEYS['st2'];OUT=Path('st2dec16fusion');OUT.mkdir(exist_ok=True)
METHODS=('dino','siglip','mean','agreement')
REGS=(.012,.045)
# Only Train masks are seen during tuning. Development is read once for the
# selected recipe from each methodological family and the exact reference.
BASE=.6921529262516751
BASE_TRAIN=[.6072527717560723,.6988282381009665,.6334839268421834]
INPUTS={'dino':'dinov2_st2_features.npz','siglip':'siglip2_frozen_features.npz'}
def build_visual():
    parts={}; available={}
    for m,path in INPUTS.items():
        cos,obs=r.vision(path)
        parts[m]=np.exp(4*(cos-1)).astype(np.float32)
        available[m]=obs[:,None]&obs[None,:]
    D,S=parts['dino'],parts['siglip'];d,s=available['dino'],available['siglip']
    both=d&s
    # Same support fallback for both fused kernels; no information is imputed
    # from labels when a painting has only one representation.
    fallback=np.where(d,D,np.where(s,S,0.))
    return {'dino':np.where(d,D,0.),'siglip':np.where(s,S,0.),
            'mean':np.where(both,.5*(D+S),fallback),
            'agreement':np.where(both,np.sqrt(D*S),fallback)}

def prediction(fit,s,vis,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    tot=fit.groupby('language')[['k','n']].sum().reindex(r.lang).fillna(0)
    pr=(tot.k.to_numpy()+3.5)/(tot.n.to_numpy()+5)
    train=simulate(fit,6,734)
    A=panel(train,pr);B=panel(s,pr)
    _,I,_,_,_,i,j,off=A
    out,J,_,_,_,rr,ll,off2=B
    k=np.zeros((len(I),L));n=np.zeros_like(k)
    k[i,j]=train.targets.k.to_numpy();n[i,j]=train.targets.n.to_numpy()
    group=grouped([items[z] for z in I])
    before=r.img
    for m,C in vis.items():
        r.img=C
        x,y=encode(A,B)
        for reg in REGS:
            fit0=fit_model(x,k,n,off,group,reg,0.)
            out[f'{m}|{reg}']=fit0(y,off2)[rr,ll]
        print('done',f,m,flush=True)
    r.img=before
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    z=t.merge(out,on=TARGET,validate='many_to_one')
    if f is None:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        z=z.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one').merge(anchor,on=K,validate='one_to_one')
        assert len(z)==2320 and z.painting.nunique()==83
        phase=dev.triples[K+['source_p_positive']]
        chk=z[K+['source_p_positive']].merge(phase,on=K,validate='one_to_one',suffixes=('','_official'))
        assert len(chk)==len(phase)
        np.testing.assert_allclose(chk.source_p_positive,chk.source_p_positive_official,rtol=0,atol=0)
    else:
        z=z.merge(oof.loc[oof.fold.eq(f)].drop(columns='fold'),on=K+['mask'],validate='one_to_one')
    assert len(z)==len(t)
    return z

def candidates(d):
    a=lg(d.anchor); out={'anchor':d.anchor}
    for reg in REGS:
        for w in (.20,.45,.75):
            for m in METHODS:
                p=lg(d[f'{m}|{reg}'])
                out[f'{m}|{reg}|{w}']=expit((1-w)*a+w*p)
        for m in ('mean','agreement'):
            univariate=.5*(lg(d[f'dino|{reg}'])+lg(d[f'siglip|{reg}']))
            for w in (.30,.65):
                # Increment beyond equally weighted individually trained controls.
                out[f'{m}_interaction|{reg}|{w}']=expit(a+w*(lg(d[f'{m}|{reg}'])-univariate))
    return out

def main():
    kernels=build_visual()
    sc=simulate(tr,4,815);cv=[];held_preds=[]
    for f,h in folds.groupby('fold'):
        p=OUT/f'fold_{f}_raw.csv.gz'
        hold=set(h.painting)
        if p.is_file():
            d=pd.read_csv(p)
            assert set(d.painting)==hold & set(sc.targets.painting)
            assert not d.duplicated(K+['mask']).any()
            print('resume',f,flush=True)
        else:
            fit=tr.loc[~tr.painting.isin(hold)]
            d=prediction(fit,subset(sc,hold),kernels,f)
            tmp=p.with_suffix('.tmp')
            d.to_csv(tmp,index=False,compression='gzip')
            tmp.replace(p)
        a=candidates(d)
        m={k:score(d,v) for k,v in a.items()}
        assert abs(m['anchor']-BASE_TRAIN[f])<1e-10
        cv.append(m);held_preds.append(d[K+['mask']].assign(fold=f,**a))
        print('fold',f,sorted(m.items(),key=lambda x:x[1])[:4],flush=True)
    mu=pd.DataFrame(cv).mean()
    families=('dino','siglip','mean','agreement','mean_interaction','agreement_interaction')
    chosen=['anchor']+[min((k for k in mu.index if k.startswith(f+'|')),key=lambda k:mu[k]) for f in families]
    print('Locked before Development:',[(k,float(mu[k])) for k in chosen],flush=True)
    pd.concat(held_preds)[K+['mask','fold']+chosen].to_csv(OUT/'fusion_oof.csv.gz',index=False)
    d=prediction(tr,dev,kernels)
    a=candidates(d)
    assert abs(score(d,a['anchor'])-BASE)<1e-10
    rep={'protocol':'prespecified visual kernel families; same masked Train predictions, model complexity and anchor; locked before scoring official Development',
         'development_rows':len(d),'development_paintings':d.painting.nunique(),
         'cv':[{k:o[k] for k in chosen} for o in cv],
         'cv_mean':{k:float(mu[k]) for k in chosen},
         'dev':{k:score(d,a[k]) for k in chosen},
         'dev_ci95':{k:ci(d,a[k],a['anchor']) for k in chosen if k!='anchor'}}
    d[K+['k','n','source_p_positive']].assign(**{k:a[k] for k in chosen}).to_csv(OUT/'fusion_scored.csv',index=False)
    (OUT/'fusion_result.json').write_text(json.dumps(rep,indent=2)+'\n')
    print(json.dumps(rep,indent=2),flush=True)
if __name__=='__main__':main()
