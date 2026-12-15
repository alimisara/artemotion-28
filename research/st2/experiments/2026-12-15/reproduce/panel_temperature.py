"""Predefined coherence temperatures on the incumbent; only weights selected on Train."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from common import *
anchor,oof=initial_predictions()
from research.st2.model import SCENARIO,TARGET,simulate
from research.data import KEYS
K=KEYS['st2']; OUT=Path('st2dec15pm')

def build(fit,s,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    p=fit.groupby('language')[['k','n']].sum().reindex(lang)
    base=(p.k+3.5)/(p.n+5.)
    src=s.sources.copy()
    src['debiased']=src.source_p_positive-src.source_language.map(base)
    agg=src.groupby(SCENARIO).debiased.agg(['size','std','mean'])
    # Fewer exposed languages and higher relative disagreement imply less
    # confidence in the signal from deviation about the language marginal.
    support=(agg['size']-4.75).clip(-3.5,3.5)/3.5
    sd=(.19-agg['std'].fillna(.19)).clip(-.19,.19)/.19
    agg=agg.assign(support=support,coherence=sd,combined=.50*(support+sd))
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    q=t.merge(agg.reset_index(),on=SCENARIO,validate='many_to_one')
    q['prior_logit']=lg(q.target_language.map(base))
    if f is None:
        g=allg.query("split=='val'").rename(columns={'language':'target_language'})
        r=q.merge(g[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one').merge(anchor,on=K,validate='one_to_one')
        assert len(r)==2320 and r.painting.nunique()==83
    else:
        a=oof.loc[oof.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        r=q.merge(a,on=K+['mask'],validate='one_to_one')
    assert len(r)==len(t)
    return r

def variants(d):
    a=lg(d.anchor); b=d.prior_logit
    res={'anchor':d.anchor}
    for u in (-.20,-.10,-.045,.045,.10,.20):
        res[f'global|{u}']=expit(a+u*(a-b))
    for k in ('support','coherence','combined'):
        for w in (.08,.16,.32):
            for c in (-.08,0.,.08):
                res[f'{k}|{w}|{c}']=expit(a+(c+w*d[k])*(a-b))
    return res

if __name__=='__main__':
    sc=simulate(tr,4,815); cv=[]; outs=[]
    for f,b in folds.groupby('fold'):
        h=set(b.painting)
        d=build(tr.loc[~tr.painting.isin(h)],subset(sc,h),f)
        p=variants(d); z={k:score(d,q) for k,q in p.items()}
        assert abs(z['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][f])<1e-8
        cv.append(z); outs.append(d[K+['mask']].assign(fold=f,**p))
        print('Fold',f,'anchor',z['anchor'],'best',sorted(z.items(),key=lambda i:i[1])[:4],flush=True)
    av=pd.DataFrame(cv).mean()
    grid=[i for i in av.index if not i.startswith('global') and i!='anchor']
    sel=min(grid,key=lambda i:av[i])
    print('Selection locked on Train:',sel,av[sel],flush=True)
    cols=['anchor',sel]
    pd.concat(outs)[K+['mask','fold']+cols].to_csv(OUT/'panel_temperature_oof.csv.gz',index=False)
    d=build(tr,dev); p=variants(d); assert abs(score(d,p['anchor'])-.6926519750332601)<1e-8
    r={'selection':sel,'cv':[{k:z[k] for k in cols} for z in cv], 'cv_mean':{k:float(av[k]) for k in cols}, 'dev':{k:score(d,p[k]) for k in cols}, 'dev_ci95':{sel:ci(d,p[sel],p['anchor'])}}
    (OUT/'panel_temperature_result.json').write_text(json.dumps(r,indent=2))
    d[K+['k','n']].assign(**{k:p[k] for k in cols}).to_csv(OUT/'panel_temperature_scored.csv',index=False)
    print(json.dumps(r,indent=2),flush=True)
