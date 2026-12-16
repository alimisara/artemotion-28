"""Paired selection against the existing 0.2 logit correction."""
from dot_cv import prepare, load_phase, validate_zip, write_submission, K, votes, st2_scores
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit, expit
import json,sys
out=Path('refine_run')
out.mkdir(exist_ok=True)
path=out/'ST2_Refined.zip'

def adjust(z,width,power,strength):
    return z*(1-strength*np.exp(-(np.abs(z)/width)**power))

def select():
    d=prepare()
    y=(d.k/d.n).to_numpy()
    # Collapse source copies after assigning their hierarchical weights.
    d=d.assign(y=y).groupby(['painting','mask','target_language'],as_index=False).agg(
        w=('w','sum'),y=('y','first'),fold=('fold','first'),p=('p_positive','first'))
    z=logit(d.p.to_numpy().clip(.01,.99))
    def score(u):
        a=expit(u).clip(.01,.99)
        return np.bincount(d.fold,weights=-d.w*(d.y*np.log2(a)+(1-d.y)*np.log2(1-a)))
    ref=score(adjust(z,1,2,.2))
    assert abs(ref.mean()-.6460714560995036)<1e-10
    rows=[]
    for width in [.5,.75,1.,1.25,1.5]:
        for power in [1,2,4,6,8]:
            for strength in [.1,.2,.3,.4,.5,.6,.7,.8,.9]:
                s=score(adjust(z,width,power,strength))
                rows.append([width,power,strength,*s,s.mean(),(s-ref).max()])
    table=pd.DataFrame(rows,columns=['width','power','strength','fold0','fold1','fold2','mean','worst_delta'])
    table=table.sort_values('mean')
    table.to_csv(out/'cv.csv',index=False)
    winner=table[table.worst_delta<=1e-12].iloc[0]
    print(ref,winner,table.head(3))
    (out/'locked.json').write_text(json.dumps(winner.to_dict(),indent=2))

def predict():
    spec=json.loads((out/'locked.json').read_text())
    phase=load_phase('.','st2')
    validate_zip('base69175.zip','st2',phase)
    d=pd.read_csv('base69175.zip')
    z=logit(d.p_positive.clip(.01,.99))
    d['p_positive']=expit(adjust(z,spec['width'],spec['power'],spec['strength'])).clip(.01,.99)
    write_submission(path,'st2',phase,{'predictions.csv':d})
    validate_zip(path,'st2',phase)

def evaluate():
    v=load_phase('.','st2').merge(pd.read_csv(path),validate='one_to_one').merge(votes('val')[['painting','language','k','n']].rename(columns={'language':'target_language'}),validate='many_to_one')
    assert len(v)==2320
    stats=st2_scores(v)
    stats.pop('by_target').to_csv(out/'languages.csv')
    (out/'dev.json').write_text(json.dumps(stats,indent=2))
    print(stats)

if __name__=='__main__':
    {'cv':select,'predict':predict,'evaluate':evaluate}[sys.argv[1]]()
