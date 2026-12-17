"""Export matching painting-fold reference probabilities after a verified attention promotion."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logit,expit
from research.metrics import st2_scores
from research.data import KEYS
p=argparse.ArgumentParser()
p.add_argument('method')
args=p.parse_args()
method,e,w=args.method.split('|'); w=float(w)
assert method in ('blend','offset')
x=pd.read_csv('st2_source_attention_oof.csv.gz')
lg=lambda p:logit(np.clip(p,.01,.99))
a=lg(x.anchor)
z=lg(x[f'reliable-{e}'])
v=expit((1-w)*a+w*z) if method=='blend' else expit(a+w*(z-lg(x[f'uniform-{e}'])))
x['gate_anchor']=v
res=x[KEYS['st2']+['mask','fold','gate_anchor']]
assert not res.duplicated(KEYS['st2']+['mask','fold']).any()
res.to_csv('st2_source_attention_anchor_oof.csv.gz',index=False)
print([st2_scores(d.assign(p_positive=d.gate_anchor))['log_loss'] for _,d in x.groupby('fold')])
