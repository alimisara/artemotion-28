"""Materialize accepted variant's matching OOF rows for later comparisons."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
from scipy.special import expit,logit
from research.data import KEYS
from research.metrics import st2_scores
from research.st2.model import SCENARIO,simulate
p=argparse.ArgumentParser()
p.add_argument('prefix')
p.add_argument('method')
p.add_argument('out')
a=p.parse_args()
f=pd.read_csv(a.prefix+'_oof.csv.gz')
key=KEYS['st2']+['mask','fold']
assert not f.duplicated(key).any()
if a.method in f:
    q=f[a.method]
else:
    mode,n,w=a.method.split('|');w=float(w)
    lg=lambda l:logit(np.clip(l,.01,.99))
    anchor=lg(f.anchor);large=lg(f[f'large-{n}']);small=lg(f[f'small-{n}'])
    q=expit((1-w)*anchor+w*large) if mode=='blend' else expit(anchor+w*(large-small))
assert pd.Series(q).between(0,1).all()
x=f[key].assign(gate_anchor=q)
groups=pd.read_csv('repo/tables/multilingual/dataset_eligible_group_votes.csv').query("split=='train'")
sc=simulate(groups,4,815)
v=sc.sources.merge(sc.targets,on=SCENARIO).merge(x,on=KEYS['st2']+['mask'],validate='one_to_one').rename(columns={'gate_anchor':'p_positive'})
assert len(v)==len(x)
cv=[st2_scores(o)['log_loss'] for _,o in v.groupby('fold')]
r=json.loads(Path(a.prefix+'_result.json').read_text())
assert np.allclose(cv,[c[a.method] for c in r['cv']],atol=1e-10,rtol=0)
x.to_csv(a.out,index=False)
print(cv)
