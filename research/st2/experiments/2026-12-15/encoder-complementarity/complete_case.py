"""Report matched encoder-coverage sensitivity without selecting new recipes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import encoder_fusion as f
from research.st2.model import SCENARIO,simulate
OUT=f.OUT
x=np.load(f.INPUTS['siglip'],allow_pickle=False)
sig=set(x['paintings'][np.isfinite(x['features']).all(1)])
x=np.load(f.INPUTS['dino'],allow_pickle=False)
dino=set(x['paintings'][np.isfinite(x['features']).all(1)])
common=sig&dino
r=json.loads((OUT/'fusion_result.json').read_text())
selected=list(r['cv_mean'])
sc=simulate(f.tr,4,815)
v=pd.read_csv(OUT/'fusion_oof.csv.gz')
a=sc.sources.merge(sc.targets,on=SCENARIO,validate='many_to_many').merge(v,on=f.K+['mask'],validate='one_to_one')
assert len(a)==len(v)
rows=[]
for i,d in a.groupby('fold'):
    use=d.loc[d.painting.isin(common)]
    rows.append({'fold':int(i),'paired_paintings':int(use.painting.nunique()),'all_scorable_paintings':int(d.painting.nunique()),
                 'log_loss':{k:f.score(use,use[k]) for k in selected}})
report={'protocol':'Train-only paired-complete-encoder-coverage sensitivity for prelocked recipes; not used for selection',
        'total_train_paintings':int(f.tr.painting.nunique()),
        'complete_train_paintings':int(len(set(f.tr.painting)&common)),
        'complete_development_paintings':int(len(set(f.dev.targets.painting)&common)),
        'train':rows}
(OUT/'fusion_complete_case_aggregate.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
