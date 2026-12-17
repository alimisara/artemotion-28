"""Conditional residual calibration, using only the three training folds for selection."""
from dot_cv import prepare,design,votes,load_phase,validate_zip,write_submission,K,T,st2_scores
from refine import adjust
from pathlib import Path
from scipy.special import expit,logit
import pandas as pd
import numpy as np
import sys,json
out=Path('adaptive_run')
out.mkdir(exist_ok=True)
path=out/'ST2_Adaptive.zip'

def candidates(x):
    z=x.scale.to_numpy()
    ref=adjust(z,.5,1,.5)
    prior=x.prior.to_numpy()
    shift=z-prior-.8
    agreement=x.dispersion.to_numpy()
    support=x['count'].to_numpy()
    contrast=x.contrast.to_numpy()
    confidence=np.exp(-2*np.abs(z))
    yield 'reference',0,ref
    gates={'agreement':agreement,'support':support,'prior':np.tanh(prior),
           'conflict':np.tanh(abs(contrast))-.4,'polarity':np.tanh(z),
           'consensus':np.tanh(shift-contrast),'surprise':np.tanh(x.surprise.to_numpy()),
           'prior_agreement':prior*agreement,'prior_support':prior*support,
           'uncertainty':confidence-.25,'agreement_support':agreement*support}
    directions={'language':prior,'contrast':contrast,'shift':shift,'central':z*confidence*4,
                'bias':np.ones(len(z)),'tail':z*(1-confidence)}
    for name,g in gates.items():
        for role,u in directions.items():
            for c in [-.2,-.1,-.05,.05,.1,.2]:
                yield name+'_'+role,c,ref+c*g*u

def cv():
    d=prepare()
    w=d.groupby(T).w.transform('sum')
    d=d.assign(weight=w).drop_duplicates(T).reset_index(drop=True)
    x=d.filter(regex='^f_').rename(columns=lambda k:k[2:])
    y=(d.k/d.n).to_numpy()
    f=d.fold.to_numpy()
    w=d.weight.to_numpy()
    mask=d['mask'].to_numpy()
    def loss(z):
        p=expit(z).clip(.01,.99)
        return -w*(y*np.log2(p)+(1-y)*np.log2(1-p))
    results=[]
    for name,c,z in candidates(x):
        l=loss(z)
        if name=='reference':
            base=l
            assert abs(l.sum()/3-.646045963135144)<1e-10
        delta=l-base
        folds=np.bincount(f,weights=delta)
        masks=np.bincount(mask,weights=delta)/np.bincount(mask,weights=w)
        results.append([name,c,*folds,*masks,l.sum()/3,folds.max(),sum(masks<0)])
    tab=pd.DataFrame(results,columns=['rule','coefficient','fold0','fold1','fold2','mask0','mask1','mask2','mask3','loss','worst','masks_improved']).sort_values('loss')
    tab.to_csv(out/'grid.csv',index=False)
    eligible=tab[(tab.worst<0)&(tab.masks_improved>=3)]
    print(eligible.head().to_string(index=False))
    best=eligible.iloc[0] if len(eligible) else tab[tab.rule=='reference'].iloc[0]
    (out/'locked.json').write_text(json.dumps(best.to_dict(),indent=2))
    print(best)
def predict():
    spec=json.loads((out/'locked.json').read_text())
    phase=load_phase('.','st2')
    validate_zip('base69175.zip','st2',phase)
    d=phase.merge(pd.read_csv('base69175.zip'),validate='one_to_one').assign(mask=0)
    fit=votes('train')
    assert set(fit.painting).isdisjoint(d.painting)
    x=design(d,fit)
    z=next(z for name,c,z in candidates(x) if name==spec['rule'] and c==spec['coefficient'])
    rows=d[K].assign(p_positive=expit(z).clip(.01,.99))
    write_submission(path,'st2',phase,{'predictions.csv':rows})
    validate_zip(path,'st2',phase)
def evaluate():
    v=load_phase('.','st2').merge(pd.read_csv(path),validate='one_to_one').merge(votes('val')[['painting','language','k','n']].rename(columns={'language':'target_language'}),validate='many_to_one')
    assert len(v)==2320
    stats=st2_scores(v)
    stats.pop('by_target').to_csv(out/'languages.csv')
    (out/'dev.json').write_text(json.dumps(stats,indent=2))
    print(stats)

if __name__=='__main__':
    {'cv':cv,'predict':predict,'evaluate':evaluate}[sys.argv[1]]()
