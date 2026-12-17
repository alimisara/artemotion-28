"""Controlled bagging across independent painting-mask draws, evaluated from the exact incumbent."""
import argparse,json
from pathlib import Path
import st2_masked_net as b
import st2_masked_net_stage2 as s
from st2_masked_net import np,pd,expit,KEYS,TARGET,SCENARIO,priors,features,logistic_matrix
from sklearn.linear_model import LogisticRegression

def comp(fit,s0,sx,sy,hold,dev,anchor):
    pr,pool=priors(fit);pr=pr.reindex(b.lang)
    assert pr.notna().all() and not set(fit.painting)&set(hold.targets.painting)
    v=b.prepare(fit);p=pr.to_numpy();labels=('clip','siglip','dino')
    y=hold.targets[TARGET].copy()
    a=b.nn_pred(fit,s0,hold,v,p,labels,(42,108,407))
    x=b.nn_pred(fit,sx,hold,v,p,labels,(153,339,821))
    z=b.nn_pred(fit,sy,hold,v,p,labels,(291,487,1171))
    y=y.assign(**{f'bag-{e}':expit((b.lg(a[e])+b.lg(x[e])+b.lg(z[e]))/3)
            for e in (10,24)}, **{f'orig-{e}':a[e] for e in (10,24)})
    if not dev:
        x0,x1=features(s0,pr,pool),features(hold,pr,pool)
        xx=logistic_matrix(x0,b.lang)
        lr=LogisticRegression(C=.03,max_iter=200)
        lr.fit(np.vstack([xx,xx]),np.repeat([1,0],len(xx)),sample_weight=np.r_[x0.k,x0.n-x0.k])
        y['anchor']=expit(.6*b.lg(lr.predict_proba(logistic_matrix(x1,b.lang))[:,1])+.4*b.lg(a[10]))
    t=hold.triples if len(hold.triples) else hold.sources.merge(hold.targets,on=SCENARIO,validate='many_to_many')
    o=t.merge(y,on=TARGET,validate='many_to_one')
    if dev:
        gold=b.groups.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor,on=KEYS['st2'],validate='one_to_one')
        assert len(o)==len(t)==2320 and o.painting.nunique()==83
    return o

def arms(o):
    a=b.lg(o.anchor); ans={'anchor':o.anchor.to_numpy()}
    for e in (10,24):
        x=b.lg(o[f'bag-{e}']);z=b.lg(o[f'orig-{e}'])
        for w in (.25,.4,.6):
            ans[f'offset|{e}|{w}']=expit(a+w*(x-z))
            ans[f'blend|{e}|{w}']=expit((1-w)*a+w*x)
    return ans
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--anchor',default='ST2_Development_Reseau_Masque_0.69398.zip')
    p.add_argument('--anchor-score',default=.6939780185610678,type=float)
    p.add_argument('--anchor-oof', default='')
    args=p.parse_args()
    gate=pd.read_csv(args.anchor_oof) if args.anchor_oof else None
    anc=pd.read_csv(args.anchor).rename(columns={'p_positive':'anchor'})
    s0=b.simulate(b.tr,12,42); sx=b.simulate(b.tr,12,1096);sy=b.simulate(b.tr,12,3729)
    hold=b.simulate(b.tr,4,815)
    cv=[]
    for f,block in b.folds.groupby('fold'):
        ts=set(block.painting); fit=b.tr.loc[~b.tr.painting.isin(ts)];fit_ids=set(fit.painting.unique())
        inner=[b.subset(g,fit_ids) for g in (s0,sx,sy)]
        o=comp(fit,*inner,b.subset(hold,ts),False,anc)
        if gate is not None:
            n_before=len(o)
            o=o.drop(columns='anchor').merge(gate.loc[gate.fold.eq(f)].drop(columns='fold'),on=KEYS['st2']+['mask'],validate='one_to_one').rename(columns={'gate_anchor':'anchor'})
            assert len(o)==n_before
        cv.append({k:b.loss(o,p) for k,p in arms(o).items()})
        ref=([.6086327850985142,.7012410435672096,.6341768652449263] if gate is not None else [.6136803391019255,.7037508670769832,.639318292905096])[int(f)]
        assert abs(cv[-1]['anchor']-ref)<1e-7
        print(f,'anchor',ref,'leaders',sorted(cv[-1].items(),key=lambda x:x[1])[:4],flush=True)
    mean=pd.DataFrame(cv).mean().sort_values()
    keys=['anchor']+[min((k for k in mean.index if k.startswith(a)),key=lambda k:mean[k]) for a in ('blend','offset')]
    print('selected',[(k,mean[k]) for k in keys],flush=True)
    o=comp(b.tr,s0,sx,sy,b.dev,True,anc); ss=arms(o)
    assert abs(b.loss(o,ss['anchor'])-args.anchor_score)<1e-8
    r={'anchor_zip':args.anchor,'cv':[{k:f[k] for k in keys} for f in cv], 'cv_mean':{k:float(mean[k]) for k in keys},'dev':{k:b.loss(o,ss[k]) for k in keys},'dev_ci95':{k:s.paired(o,ss[k],ss['anchor']) for k in keys[1:]},'cv_limit':'CV anchor uses reproduced gate on painting-fold predictions (stacking is not fully nested); Development anchor is exact.' if gate is not None else 'CV anchor reconstructs the 0.69398 winning configuration; Development anchor is exact.'}
    print(json.dumps(r,indent=2),flush=True)
    Path('st2_mask_seed_bagging_result.json').write_text(json.dumps(r,indent=2))
    o[KEYS['st2']+['source_p_positive','k','n']].assign(**{k:ss[k] for k in keys[1:]}).to_csv('st2_mask_seed_bagging_scored.csv',index=False)
if __name__=='__main__':main()
