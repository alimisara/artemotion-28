"""Conditional calibration based on fold-specific language response statistics."""
from adaptive import prepare,design,votes,load_phase,validate_zip,write_submission,K,T,st2_scores
from pathlib import Path
from scipy.special import expit,logit
import pandas as pd
import numpy as np
import sys,json
out=Path('lang_run')
out.mkdir(exist_ok=True)
path=out/'ST2_Language.zip'

def enrich(d,fit):
    a=fit.copy()
    group=a.groupby('language').p_positive
    a['r']=a.p_positive-group.transform('mean')
    art=a.groupby('painting').r
    a['peer']=(art.transform('sum')-a.r)/(art.transform('size')-1).replace(0,np.nan)
    a['residual']=(a.r-a.peer)**2
    a['unanimous']=a.p_positive.isin([0,1]).astype(float)
    a['cross']=a.r*a.peer
    a['peer2']=a.peer**2
    a['third']=a.r**3
    agg=a.groupby('language').agg(count=('r','size'),spread=('r','std'),noise=('residual','mean'),
        cross=('cross','mean'),peer2=('peer2','mean'),extremes=('unanimous','mean'),skew=('third','mean'))
    agg['slope']=agg.cross/agg.peer2
    agg['density']=np.log(agg['count'])
    for name in ['spread','noise','extremes','slope','density','skew']:
        v=agg[name]
        score=((v-v.median())/v.std()).clip(-2,2)*agg['count']/(agg['count']+50)
        d['f_l_'+name]=d.target_language.map(score).fillna(0)
    return d

def candidates(x):
    z=x.scale.to_numpy()
    prior=x.prior.to_numpy()
    ref=z*(1-.5*np.exp(-2*abs(z)))+.2*np.tanh(x.surprise.to_numpy())*prior
    yield 'reference',0,ref
    terms=dict(intercept=np.ones(len(z)),prior=prior,contrast=x.contrast.to_numpy(),
        panel=z-prior-.8,disagreement=x.dispersion.to_numpy(),support=x['count'].to_numpy(),
        confidence=np.tanh(z),center=z*np.exp(-z*z),extreme=x.extreme.to_numpy(),
        surprise=np.tanh(x.surprise.to_numpy()))
    for key in x.columns:
        if key.startswith('l_'):
            for name,t in terms.items():
                delta=x[key].to_numpy()*t
                for c in [-.15,-.08,-.04,-.02,.02,.04,.08,.15]:
                    yield key+'_'+name,c,ref+c*delta
def cv():
    d=prepare()
    g=votes('train')
    d=pd.concat([enrich(part.copy(),g[~g.painting.isin(part.painting)]) for _,part in d.groupby('fold')],ignore_index=True)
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
            assert abs(l.sum()/3-.6456085250591584)<1e-10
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
    extra=enrich(d.copy(),fit).filter(regex='^f_l_')
    for key in extra: x[key[2:]]=extra[key]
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
