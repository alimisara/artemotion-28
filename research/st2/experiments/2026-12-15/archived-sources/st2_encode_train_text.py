"""Derive one fixed multilingual caption vector per official Train painting."""
import os,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import torch
from transformers import AutoModel,AutoTokenizer
torch.set_num_threads(int(os.getenv('TEXT_THREADS','5')))
torch.set_num_interop_threads(1)
modelp='var/st2-e5'
tok=AutoTokenizer.from_pretrained(modelp,local_files_only=True)
enc=AutoModel.from_pretrained(modelp,local_files_only=True).eval()
s=pd.read_csv('repo/annotations/artelingo28_train_val.csv',usecols=['split','language','painting','caption'])
ok=set(pd.read_csv('repo/tables/multilingual/dataset_eligible_group_votes.csv').query("split=='train'").painting)
assert not ok & set(s.loc[s.split.eq('val'),'painting'])
q=s.loc[s.split.eq('train')&s.painting.isin(ok)].dropna(subset=['caption']).drop_duplicates(['painting','language','caption']).copy()
q=q.loc[q.caption.str.len().ge(4)]
q['pri']=pd.util.hash_pandas_object(q[['painting','language','caption']],index=False).to_numpy()
q=q.sort_values(['painting','pri'],kind='mergesort').drop_duplicates(['painting','language']).groupby('painting',sort=False).head(8)
names=sorted(ok)
assert set(q.painting)==ok
out=[]; ts=['passage: '+c for c in q.caption]
D=Path('var/st2-e5-batches');D.mkdir(exist_ok=True)
assert len(ts)>5000
pin=json.loads(Path(modelp,'model-meta.json').read_text())['sha']
with torch.inference_mode():
    for i in range(0,len(ts),64):
        cache=D/f'{i:05d}.npz'
        h=hashlib.sha256('\u241e'.join(ts[i:i+64]).encode()).hexdigest()
        if cache.exists():
            p=np.load(cache,allow_pickle=False);assert p['hash'].item()==h and p['pin'].item()==pin;u=p['y']
        else:
            d=tok(ts[i:i+64],padding=True,truncation=True,max_length=52,return_tensors='pt')
            yy=enc(**d).last_hidden_state
            ma=d.attention_mask[:,:,None]
            u=torch.nn.functional.normalize((yy*ma).sum(1)/ma.sum(1),dim=-1).numpy()
            with cache.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,y=u,hash=h,pin=pin)
            cache.with_suffix('.tmp').replace(cache)
        out.append(u)
        if i%1024==0:print('train captions',i+len(u),'/',len(ts),flush=True)
Y=np.concatenate(out)
v=pd.DataFrame(Y,index=q.painting.to_numpy()).groupby(level=0).mean().reindex(names).to_numpy()
assert v.shape[0]==len(names) and np.isfinite(v).all()
np.savez_compressed('st2_train_caption_e5.npz',paintings=np.array(names),features=v,pin=pin,n_caps=len(q))
print('encoded',len(v),'Train paintings with',len(q),'captions; no Development or Evaluation captions',flush=True)
