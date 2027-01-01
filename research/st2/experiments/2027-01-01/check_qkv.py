"""Numerically verify the archived DINO rank-8 adapter cache representation."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image,ImageOps
from encode_dino_cpu import PIN,WEIGHT_SHA,sha
import subprocess

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--images',type=Path,default=Path('images'))
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--last-block',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    assert sha(a.checkpoint)==WEIGHT_SHA
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    torch.set_num_threads(5);torch.set_num_interop_threads(1)
    sys.path.insert(0,str(a.source.resolve()))
    from dinov2.hub.backbones import dinov2_vits14
    dino=dinov2_vits14(pretrained=False)
    dino.load_state_dict(torch.load(a.checkpoint,weights_only=True,map_location='cpu'),strict=True);dino.eval()
    with np.load(a.cache,allow_pickle=False) as z:
        ids=z['paintings'];sel=np.linspace(0,len(ids)-1,12,dtype=int)
        cls,q,k,v=[torch.from_numpy(z[n][sel]).float() for n in ('cls','q','k','v')]
    # Explicit archive parameter equality to the instantiated official model.
    with np.load(a.last_block,allow_pickle=False) as wb:
        for n in wb.files:assert np.array_equal(wb[n],dino.state_dict()[n].numpy())
    paths={f.stem:f for f in a.images.rglob('*') if f.suffix.lower() in ('.jpg','.jpeg','.png','.webp')}
    im=[]
    for ident in ids[sel]:
        with Image.open(paths[ident]) as x:
            x=ImageOps.pad(x.convert('RGB'),(126,126),method=Image.Resampling.BICUBIC,color=(124,116,104))
            im.append(np.asarray(x,dtype='float32')/255)
    x=(torch.from_numpy(np.stack(im)).permute(0,3,1,2)-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    b=dino.blocks[-1]
    with torch.inference_mode():
        direct=dino.forward_features(x)['x_norm_clstoken']
        attn=F.scaled_dot_product_attention(q[:,:,None,:],k,v).reshape(len(sel),384)
        h=cls+b.ls1(b.attn.proj(attn))
        h=h+b.ls2(b.mlp(b.norm2(h)))
        reconstructed=dino.norm(h)
        err=float((direct-reconstructed).abs().max())
        cos=float(F.cosine_similarity(direct,reconstructed).min())
    # Cache keys/values intentionally stored as half precision.
    assert cos>0.99999 and err<.015,(err,cos)
    out={'cache_paintings':len(ids),'checked':len(sel),'input_size':126,'max_abs_error':err,'min_cosine_similarity':cos,'pass':True,'cache_sha256':sha(a.cache),'last_block_sha256':sha(a.last_block)}
    a.out.write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
