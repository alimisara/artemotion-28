"""Cache frozen DINOv2 inputs for a rank-8 adapter in the final image block."""
import sys,os,time
from pathlib import Path
import torch,pandas as pd,numpy as np
from PIL import Image,ImageOps
from torch.nn import functional as F
sys.path.insert(0,'checkpoints/dinov2/code')
from dinov2.hub.backbones import dinov2_vits14
torch.set_num_threads(5);torch.set_num_interop_threads(1)
dino=dinov2_vits14(pretrained=False)
dino.load_state_dict(torch.load('checkpoints/dinov2/dino.pth',weights_only=True,map_location='cpu'),strict=True)
dino.eval()
bl=[b for b in dino.modules() if hasattr(b,'attn') and hasattr(b,'norm1') and hasattr(b,'mlp')]
assert len(bl)==12
d=dino.state_dict()
params={k:v.numpy() for k,v in d.items() if k.startswith('blocks.11.') or k.startswith('norm.')}
assert 'blocks.11.attn.qkv.weight' in params
np.savez('st2_dino_last_block.npz',**params)
group=pd.read_csv('repo/tables/multilingual/dataset_eligible_group_votes.csv')
phase=pd.read_csv('repo/phase_inputs/dev/st2_test.csv')
ids=sorted(set(group.query("split=='train'").painting)|set(phase.painting))
p=pd.read_csv('repo/annotations/artelingo28_train_val.csv',usecols=['painting','image_name']).drop_duplicates().set_index('painting').image_name
assert p.index.is_unique
size=126
def load(id):
    with Image.open(Path('repo/images')/p.loc[id]) as x:
        x=ImageOps.pad(x.convert('RGB'),(size,size),method=Image.Resampling.BICUBIC,color=(124,116,104))
        return np.asarray(x,dtype='float32')/255
mean=torch.tensor([.485,.456,.406])[None,:,None,None]
sd=torch.tensor([.229,.224,.225])[None,:,None,None]
out=[]; qq=[]; kk=[]; vv=[]
dest=Path('st2_qkv_batches');dest.mkdir(exist_ok=True)
with torch.inference_mode():
    for i in range(0,len(ids),24):
        a=ids[i:i+24]; pp=dest/f'{i:05}.npz'
        if pp.exists():
            zz=np.load(pp,allow_pickle=False)
            assert zz['id'].tolist()==a
            h0,q,k,v=[zz[x] for x in ('cls','q','k','v')]
        else:
            x=(torch.from_numpy(np.stack([load(id) for id in a])).permute(0,3,1,2)-mean)/sd
            h=dino.prepare_tokens_with_masks(x)
            for blk in bl[:-1]:h=blk(h)
            xx=bl[-1].norm1(h)
            b,n,c=xx.shape
            t=bl[-1].attn.qkv(xx).reshape(b,n,3,6,64)
            q=t[:,0,0];k=t[:,:,1].permute(0,2,1,3);v=t[:,:,2].permute(0,2,1,3)
            if i==0:
                aout=F.scaled_dot_product_attention(q[:,:,None,:],k,v).reshape(b,384)
                zz=h[:,0]+bl[-1].ls1(bl[-1].attn.proj(aout))
                zz=zz+bl[-1].ls2(bl[-1].mlp(bl[-1].norm2(zz)))
                assert (dino.norm(zz)-dino.norm(bl[-1](h)[:,0])).abs().max().item()<2e-4
            h0=h[:,0].numpy()
            q=q.numpy()
            k=k.numpy().astype('float16');v=v.numpy().astype('float16')
            with pp.with_suffix('.tmp').open('wb') as f:np.savez(f,id=a,cls=h0,q=q,k=k,v=v)
            pp.with_suffix('.tmp').replace(pp)
        out.append(h0);qq.append(q);kk.append(k);vv.append(v)
        if i%120==0 or i+24>=len(ids): print(min(i+24,len(ids)),len(ids),flush=True)
f=Path('st2_dino_qkv_cache.npz')
with f.with_suffix('.tmp').open('wb') as fp:np.savez(fp,paintings=ids,cls=np.concatenate(out),q=np.concatenate(qq),k=np.concatenate(kk),v=np.concatenate(vv))
f.with_suffix('.tmp').replace(f)
