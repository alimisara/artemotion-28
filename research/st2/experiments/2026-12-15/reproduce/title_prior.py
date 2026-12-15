"""Audit additional semantic signal of the official artwork title, against a no-title control."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.special import expit
import kernel_regression as r
from kernel_regression import tr,dev,allg,items,xi,lang,folds,subset,score,ci,lg,anchor,oof,panel,encode,fit_model,grouped,K,OUT,TARGET,SCENARIO,L,simulate

z=np.load(OUT/'title_e5.npz',allow_pickle=False)
assert np.array_equal(z['paintings'],items)
title=z['features']; available=z['usable']
visual=r.img.copy()
def kernels(train_indices):
    # Center only against fit title vectors; no information from held-out
    # labels, artist names, date, or style annotations enters title vectors.
    V=title.copy()
    V[available]-=V[train_indices[available[train_indices]]].mean(0)
    V/=np.linalg.norm(V,axis=1,keepdims=True).clip(.01)
    dist=np.exp(3.25*(V@V.T-1))
    compatible=available[:,None]&available[None,:]
    T=dist*compatible
    # Fallback to the unchanged image kernel when any title is missing.
    return {'none':visual,'mixed':np.where(compatible,.55*visual+.45*T,visual),'title':T}

def compute(fit,s,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    m=fit.groupby('language')[['k','n']].sum().reindex(lang).fillna(0)
    p0=(m.k.to_numpy()+3.5)/(m.n.to_numpy()+5.)
    in_s=simulate(fit,6,734)
    A=panel(in_s,p0); B=panel(s,p0)
    _,I,_,_,_,i,j,off=A
    out,J,_,_,_,g,h,off2=B
    k=np.zeros((len(I),L));n=np.zeros_like(k)
    k[i,j]=in_s.targets.k.to_numpy(); n[i,j]=in_s.targets.n.to_numpy()
    gg=grouped([items[z] for z in I])
    for nm,U in kernels(np.unique(I)).items():
        r.img=U
        x,y=encode(A,B)
        model=fit_model(x,k,n,off,gg,.012,0.)
        out[nm]=model(y,off2)[g,h]
    r.img=visual
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    d=t.merge(out,on=TARGET,validate='many_to_one')
    if f is None:
        gt=allg.query("split=='val'").rename(columns={'language':'target_language'})
        d=d.merge(gt[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one').merge(anchor,on=K,validate='one_to_one')
        assert len(d)==2320 and d.painting.nunique()==83
    else:
        d=d.merge(oof.loc[oof.fold.eq(f)].drop(columns='fold'),on=K+['mask'],validate='one_to_one')
    assert len(d)==len(t)
    return d
def arms(d):
    a=lg(d.anchor); b=lg(d['none'])
    p={'anchor':d.anchor,'no_title_control':expit(.75*a+.25*b)}
    for method in ('mixed','title'):
        z=lg(d[method])
        for w in (.25,.55,1.):
            p[f'{method}_blend|{w}']=expit((1-w)*a+w*z)
            p[f'{method}_delta|{w}']=expit(a+w*(z-b))
    return p
def main():
    sc=simulate(tr,4,815);cv=[];oo=[]
    for f,h in folds.groupby('fold'):
        fit=tr.loc[~tr.painting.isin(h.painting)]
        d=compute(fit,subset(sc,set(h.painting)),f)
        a=arms(d);o={k:score(d,p) for k,p in a.items()}
        assert abs(o['anchor']-[.6072527717560723,.6988282381009665,.6334839268421834][f])<1e-8
        cv.append(o);oo.append(d[K+['mask']].assign(fold=f,**a))
        print('Fold',f,'best',sorted(o.items(),key=lambda a:a[1])[:5],flush=True)
    m=pd.DataFrame(cv).mean()
    keys=['anchor','no_title_control']+[min((k for k in m.index if k.startswith(typ+'|')),key=lambda k:m[k]) for typ in ('mixed_blend','title_blend','mixed_delta','title_delta')]
    print('Train locked',[(k,float(m[k])) for k in keys],flush=True)
    pd.concat(oo)[K+['mask','fold']+keys].to_csv(OUT/'title_oof.csv.gz',index=False)
    d=compute(tr,dev);a=arms(d)
    assert abs(score(d,a['anchor'])-.6921529262516751)<1e-8
    z={'cv':[{k:o[k] for k in keys} for o in cv], 'cv_mean':{k:float(m[k]) for k in keys}, 'dev':{k:score(d,a[k]) for k in keys}, 'dev_ci95':{k:ci(d,a[k],a['anchor']) for k in keys if k!='anchor'}}
    d[K+['k','n','source_p_positive']].assign(**{k:a[k] for k in keys}).to_csv(OUT/'title_scored.csv',index=False)
    (OUT/'title_result.json').write_text(json.dumps(z,indent=2))
    print(json.dumps(z,indent=2),flush=True)
if __name__=='__main__':main()
