"""Validate a selected experiment candidate, write Development ZIP, and rescore round trip."""
import argparse,json
from pathlib import Path
import pandas as pd
from research.data import KEYS
from research.metrics import st2_scores
from research.submission import write_submission,validate_zip
parser=argparse.ArgumentParser()
parser.add_argument('experiment');parser.add_argument('method');parser.add_argument('slug')
args=parser.parse_args()
r=json.loads(Path(args.experiment+'_result.json').read_text())
d=pd.read_csv(args.experiment+'_scored.csv').rename(columns={args.method:'p_positive'})
phase=pd.read_csv('repo/phase_inputs/dev/st2_test.csv')
s=r['dev'][args.method]
p=f'ST2_Development_{args.slug}_{s:.5f}.zip'
assert abs(st2_scores(d)['log_loss']-s)<1e-10
write_submission(p,'st2',phase,{'predictions.csv':d[KEYS['st2']+['p_positive']]})
validate_zip(p,'st2',phase)
d=d.drop(columns='p_positive').merge(pd.read_csv(p),on=KEYS['st2'],validate='one_to_one')
assert len(d)==len(phase)==2320 and d.painting.nunique()==83
assert abs(st2_scores(d)['log_loss']-s)<1e-10
print(json.dumps({'zip':p,'score':s,'dev_eval_support':st2_scores(d,evaluation=True)['log_loss']}))
