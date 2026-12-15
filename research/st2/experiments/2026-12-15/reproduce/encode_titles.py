"""Local encoder for titles parsed solely from official allowed artwork identifiers."""
import re, os
from pathlib import Path
import numpy as np,pandas as pd
import torch
from transformers import AutoModel,AutoTokenizer
torch.set_num_threads(5);torch.set_num_interop_threads(1)
REPO=Path(os.environ.get('ARTEMOTION_REPO','repo')).expanduser().resolve()
Path('st2dec15night').mkdir(exist_ok=True)
p=os.environ.get('ST2_TITLE_ENCODER','var/st2-e5')
tok=AutoTokenizer.from_pretrained(p,local_files_only=True)
m=AutoModel.from_pretrained(p,local_files_only=True).eval()
t=pd.read_csv(REPO/'tables/multilingual/dataset_eligible_group_votes.csv',usecols=['split','painting'])
tr=set(t.loc[t.split.eq('train'),'painting'])
dev=set(pd.read_csv(REPO/'phase_inputs/dev/st2_test.csv',usecols=['painting']).painting)
assert tr.isdisjoint(dev)
names=sorted(tr|dev)
title=[]
for f in names:
    artist,s,q=f.partition('_')
    q=re.sub(r'(?:-|_)(?:(?:1[0-9]{3}|20[0-2][0-9])(?:\(\d+\))?(?:-(?:1[0-9]{3}|20[0-2][0-9]))?|\d+)$','',q)
    q=q.replace('-',' ').replace('_',' ').strip()
    title.append(q if s and q and q not in ('unknown','untitled','no title','sans titre') else '')
unique=sorted({x for x in title if x})
Y=[]
with torch.inference_mode():
    for i in range(0,len(unique),48):
        d=tok(['passage: '+w for w in unique[i:i+48]],max_length=32,truncation=True,padding=True,return_tensors='pt')
        z=m(**d).last_hidden_state; a=d.attention_mask[:,:,None]
        Y.append(torch.nn.functional.normalize((z*a).sum(1)/a.sum(1),dim=-1).numpy())
        if i%240==0:print('encoded',i+len(Y[-1]),'of',len(unique),flush=True)
ix=dict(zip(unique,np.concatenate(Y)))
V=np.array([ix.get(w,np.zeros(384,np.float32)) for w in title],dtype=np.float32)
np.savez_compressed('st2dec15night/title_e5.npz',paintings=np.array(names),features=V,usable=V.any(1))
print('Title vectors:',len(V),'usable:',int(V.any(1).sum()),flush=True)
