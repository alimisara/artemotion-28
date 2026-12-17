"""Matched DINOv2 Base-vs-Small masked model, with unmodified Development incumbent."""
from pathlib import Path
import json,argparse
import st2_masked_net as m
import st2_masked_net_stage2 as s
from st2_masked_net import np,pd,expit,KEYS,TARGET,SCENARIO,priors
def arm(o):
    a=m.lg(o.anchor);rs={'anchor':o.anchor}
    for e in (10,24):
        v=m.lg(o[f'large-{e}']);u=m.lg(o[f'small-{e}'])
        for w in (.20,.40):
            rs[f'blend|{e}|{w}']=expit((1-w)*a+w*v)
            rs[f'offset|{e}|{w}']=expit(a+w*(v-u))
    return rs
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--anchor',default='ST2_Development_Reseau_Masque_Poids_Adaptatif_0.69322.zip')
    p.add_argument('--anchor-score',default=.6932202408789294,type=float)
    p.add_argument('--oof',default='st2_adaptive_gate_oof.csv.gz')
    u=p.parse_args()
    a=np.load('dinov2_base_st2_features.npz',allow_pickle=False)
    m.views['dinob']=pd.DataFrame(a['features'],index=a['paintings']).reindex(m.ids).to_numpy(dtype='float32')
    assert np.isfinite(m.views['dinob']).all()
    anc=pd.read_csv(u.anchor).rename(columns={'p_positive':'anchor'});oof=pd.read_csv(u.oof)
    def comp(fit,s0,s1,f=None,dev=False):
        v=m.prepare(fit);prior=priors(fit)[0].reindex(m.lang).to_numpy()
        out=s1.targets[TARGET].copy()
        for k,enc in [('small','dino'),('large','dinob')]:
            r=m.nn_pred(fit,s0,s1,v,prior,('clip','siglip',enc),(42,108,407))
            out=out.assign(**{f'{k}-{p}':q for p,q in r.items()})
        t=s1.triples if len(s1.triples) else s1.sources.merge(s1.targets,on=SCENARIO,validate='many_to_many')
        o=t.merge(out,on=TARGET,validate='many_to_one')
        if dev:
             gold=m.groups.query("split=='val'").rename(columns={'language':'target_language'})
             o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
             o=o.merge(anc,on=KEYS['st2'],validate='one_to_one')
             assert len(o)==2320 and o.painting.nunique()==83
        else:
             o=o.merge(oof.loc[oof.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'}),on=KEYS['st2']+['mask'],validate='one_to_one')
        assert len(o)==len(t)
        return o
    ss=m.simulate(m.tr,12,42);hh=m.simulate(m.tr,4,815); cv=[];outs=[]
    for f,b in m.folds.groupby('fold'):
        h=set(b.painting);fit=m.tr.loc[~m.tr.painting.isin(h)]
        o=comp(fit,m.subset(ss,set(fit.painting)),m.subset(hh,h),f=f)
        cv.append({k:m.loss(o,p) for k,p in arm(o).items()});outs.append(o.assign(fold=f))
        if u.oof=='st2_adaptive_gate_oof.csv.gz': assert abs(cv[-1]['anchor']-[.6086327850985142,.7012410435672096,.6341768652449263][int(f)])<1e-7
        print(f,sorted(cv[-1].items(),key=lambda k:k[1])[:4],flush=True)
    av=pd.DataFrame(cv).mean().sort_values()
    ks=['anchor']+[min((k for k in av.index if k.startswith(a)),key=lambda k:av[k]) for a in ('blend','offset')]
    o=comp(m.tr,ss,m.dev,dev=True); rr=arm(o)
    assert abs(m.loss(o,o.anchor)-u.anchor_score)<1e-8
    r={'cv':[{k:f[k] for k in ks} for f in cv],'cv_mean':{k:float(av[k]) for k in ks},
       'dev':{k:m.loss(o,rr[k]) for k in ks},'dev_ci95':{k:s.paired(o,rr[k],rr['anchor']) for k in ks[1:]}}
    print(json.dumps(r,indent=2))
    Path('st2_dino_base_compare_result.json').write_text(json.dumps(r,indent=2))
    o[KEYS['st2']+['source_p_positive','k','n']].assign(**{k:rr[k] for k in ks[1:]}).to_csv('st2_dino_base_compare_scored.csv',index=False)
    pd.concat(outs).to_csv('st2_dino_base_compare_oof.csv.gz',index=False)
if __name__=='__main__':main()
