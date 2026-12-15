"""Extract the Meta DINOv2 ViT-S/14 CLS embeddings for official ST2 artworks."""
import os,sys,time,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image,ImageOps
import torch
import torch.nn.functional as F

home=Path(os.environ.get('DINO_HOME','checkpoints/dinov2'))
sys.path.insert(0,str(home/'code'))
from dinov2.hub.backbones import dinov2_vits14
torch.set_num_threads(int(os.environ.get('DINO_THREADS','5')))
torch.set_num_interop_threads(1)
size=int(os.environ.get('DINO_SIZE','168'))
assert size%14==0
parts=Path(f'dino_st2_spatial_parts_{size}');parts.mkdir(exist_ok=True)
phase=pd.read_csv('repo/phase_inputs/dev/st2_test.csv')
groups=pd.read_csv('repo/tables/multilingual/dataset_eligible_group_votes.csv')
ids=sorted(set(phase.painting)|set(groups.query("split=='train'").painting))
paths=pd.read_csv('repo/annotations/artelingo28_train_val.csv',usecols=['painting','image_name']).drop_duplicates().set_index('painting').image_name
assert paths.index.is_unique
weights=home/'dino.pth'
sha=hashlib.file_digest(weights.open('rb'),'sha256').hexdigest()
model=dinov2_vits14(pretrained=False)
model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
model.eval()
def load(p):
    with Image.open(Path('repo/images')/paths.loc[p]) as im:
        im=ImageOps.pad(im.convert('RGB'),(size,size),method=Image.Resampling.BICUBIC,color=(124,116,104))
        return np.asarray(im,dtype='float32')/255
mean=torch.tensor([.485,.456,.406])[None,:,None,None]
sd=torch.tensor([.229,.224,.225])[None,:,None,None]
vectors=[]; patches=[]; start=time.monotonic()
batch=24
for i in range(0,len(ids),batch):
    names=ids[i:i+batch]; cache=parts/f'{i:05}.npz'
    if cache.exists():
        z=np.load(cache,allow_pickle=False)
        assert z['ids'].tolist()==names and z['sha'].item()==sha
        f,g=z['cls'],z['patch']
    else:
        x=(torch.from_numpy(np.stack([load(p) for p in names])).permute(0,3,1,2)-mean)/sd
        with torch.inference_mode():
            o=model.forward_features(x)
            f=F.normalize(o['x_norm_clstoken'],dim=1).numpy()
            patch=o['x_norm_patchtokens'].reshape(len(names),size//14,size//14,384).permute(0,3,1,2)
            g=F.normalize(F.adaptive_avg_pool2d(patch,(3,3)).flatten(2).transpose(1,2),dim=-1).numpy()
        assert f.shape==(len(names),384) and g.shape==(len(names),9,384) and np.isfinite(f).all() and np.isfinite(g).all()
        with cache.with_suffix('.tmp').open('wb') as wf: np.savez_compressed(wf,ids=names,sha=sha,cls=f,patch=g)
        cache.with_suffix('.tmp').replace(cache)
    vectors.append(f);patches.append(g)
    if i%120==0 or i+batch>=len(ids): print(i+len(names),len(ids),round(time.monotonic()-start,1),flush=True)
np.savez_compressed('dinov2_st2_spatial_features.npz',paintings=ids,features=np.concatenate(vectors),patch_mean=np.concatenate(patches))
Path('dinov2_st2_spatial_manifest.json').write_text(json.dumps({'model':'dinov2_vits14','input_size':size,'letterbox':True,'weights_sha256':sha,'source_revision':json.load((home/'pin.json').open())['sha'],'paintings':len(ids)},indent=2))
