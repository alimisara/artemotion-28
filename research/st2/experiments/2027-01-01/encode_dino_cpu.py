"""Rebuild DINOv2 small CLS and patch-mean embeddings from image files.
Source: facebookresearch/dinov2, explicit local checkout and official weights.
No annotations or phase labels required at inference; IDs from image file stems.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,time
import numpy as np
from PIL import Image,ImageOps
import torch
import torch.nn.functional as F

PIN='7764ea0f912e53c92e82eb78a2a1631e92725fc8'
WEIGHT_SHA='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
SIZE=168

def sha(p):
    with open(p,'rb') as r:return hashlib.file_digest(r,'sha256').hexdigest()

def predict(model,paths):
    arrays=[]
    for p in paths:
        with Image.open(p) as im:
            im=ImageOps.pad(im.convert('RGB'),(SIZE,SIZE),method=Image.Resampling.BICUBIC,color=(124,116,104))
            arrays.append(np.asarray(im,dtype='float32')/255)
    x=torch.from_numpy(np.stack(arrays)).permute(0,3,1,2)
    x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode():
        o=model.forward_features(x)
        f=F.normalize(o['x_norm_clstoken'],dim=1).numpy()
        g=F.normalize(o['x_norm_patchtokens'].mean(1),dim=1).numpy()
    for v in (f,g):
        assert v.shape==(len(paths),384) and np.isfinite(v).all()
        assert np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-5)
    return f,g

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--images',type=Path,default=Path('images'))
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--probe',action='store_true')
    a=p.parse_args()
    assert sha(a.checkpoint)==WEIGHT_SHA
    rev=subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()
    assert rev==PIN
    sys.path.insert(0,str(a.source.resolve()))
    from dinov2.hub.backbones import dinov2_vits14
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    model=dinov2_vits14(pretrained=False)
    model.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True),strict=True);model.eval()
    paths={}
    for f in sorted(a.images.rglob('*')):
        if f.suffix.lower() in ('.jpg','.jpeg','.png','.webp'):
            assert f.stem not in paths,f.stem
            paths[f.stem]=f
    ids=sorted(paths)
    assert len(ids)>0
    a.out.mkdir(parents=True,exist_ok=True)
    manifest={'source_revision':rev,'weights_sha256':WEIGHT_SHA,'input_size':SIZE,'torch_version':torch.__version__,'images':len(ids),'batch':a.batch,'threads':a.threads}
    # Numerical and row alignment test independent of labels.
    probe=ids[:min(4,len(ids))]
    x,y=predict(model,[paths[i] for i in probe])
    z,w=predict(model,[paths[i] for i in probe[::-1]])
    single=np.vstack([predict(model,[paths[i]])[0] for i in probe])
    err=float(max(np.max(np.abs(x-z[::-1])),np.max(np.abs(y-w[::-1])),np.max(np.abs(x-single))))
    assert err<1e-5, err
    manifest['probe_max_abs_error']=err
    print('Probe',manifest,flush=True)
    if a.probe:
        (a.out/'probe.json').write_text(json.dumps(manifest,indent=2)+'\n');return
    parts=a.out/'parts';parts.mkdir(exist_ok=True)
    fs=[];gs=[];t=time.monotonic()
    for i in range(0,len(ids),a.batch):
        names=ids[i:i+a.batch]; dest=parts/f'{i:05d}.npz'
        # Digest protects against stale batch caches after images or source change.
        hashes=[sha(paths[n]) for n in names]
        key=hashlib.sha256(json.dumps([manifest, names, hashes],sort_keys=True).encode()).hexdigest()
        if dest.exists():
            with np.load(dest,allow_pickle=False) as d:
                assert d['key'].item()==key and d['ids'].tolist()==names
                f,g=d['cls'],d['patch']
        else:
            f,g=predict(model,[paths[n] for n in names])
            with dest.with_suffix('.tmp').open('wb') as wr:
                np.savez_compressed(wr,key=key,ids=names,cls=f,patch=g)
            dest.with_suffix('.tmp').replace(dest)
        fs.append(f);gs.append(g)
        if i%120==0 or i+a.batch>=len(ids):
            print(f'{i+len(names)}/{len(ids)} {time.monotonic()-t:.1f}s',flush=True)
    bank=a.out/'dino_features.npz'
    with bank.with_suffix('.tmp').open('wb') as wr:
        np.savez_compressed(wr,paintings=ids,features=np.concatenate(fs),patch_mean=np.concatenate(gs))
    bank.with_suffix('.tmp').replace(bank)
    manifest['feature_bank_sha256']=sha(bank)
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
