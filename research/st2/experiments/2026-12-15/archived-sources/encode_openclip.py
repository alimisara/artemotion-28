import json, os, time
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms import Compose, Resize, CenterCrop, InterpolationMode, ToTensor, Normalize
from safetensors import safe_open
torch.set_num_threads(int(os.environ.get("V_THREADS","7")))
torch.set_num_interop_threads(1)
root=Path("repo")
config=json.loads(Path("checkpoints/openclip/open_clip_config.json").read_text())
transform=Compose([Resize(224, interpolation=InterpolationMode.BICUBIC),CenterCrop(224),ToTensor(),Normalize(config["preprocess_cfg"]["mean"],config["preprocess_cfg"]["std"])])
src=pd.read_csv(root/"annotations/artelingo28_train_val.csv",usecols=["painting","image_name"]).drop_duplicates()
assert not src.painting.duplicated().any()
paths=src.set_index("painting").image_name.to_dict()
ids=np.load("siglip2_frozen_features.npz",allow_pickle=False)["paintings"]
assert len(set(ids))==len(ids)
pfx="visual."
with safe_open("checkpoints/openclip/openclip.safetensors",framework="pt",device="cpu") as sf:
    w={k[len(pfx):]:sf.get_tensor(k).float() for k in sf.keys() if k.startswith(pfx)}
def layer(x,k):
    return F.layer_norm(x,(768,),w[k+".weight"],w[k+".bias"])
def linear(x,k):
    return F.linear(x,w[k+".weight"],w[k+".bias"])
def encode(x):
    x=F.conv2d(x,w["conv1.weight"],stride=32).flatten(2).transpose(1,2)
    x=torch.cat([w["class_embedding"].expand(x.shape[0],1,-1),x],dim=1)+w["positional_embedding"]
    x=layer(x,"ln_pre")
    for i in range(12):
        n=f"transformer.resblocks.{i}."
        y=layer(x,n+"ln_1")
        q,k,v=F.linear(y,w[n+"attn.in_proj_weight"],w[n+"attn.in_proj_bias"]).view(len(x),50,3,12,64).permute(2,0,3,1,4)
        a=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(len(x),50,768)
        x=x+linear(a,n+"attn.out_proj")
        x=x+linear(F.gelu(linear(layer(x,n+"ln_2"),n+"mlp.c_fc")),n+"mlp.c_proj")
    return F.normalize(layer(x[:,0],"ln_post")@w["proj"],dim=-1)
t=time.time()
dest=Path("openclip_parts");dest.mkdir(exist_ok=True)
parts=[]
with torch.inference_mode():
    for i in range(0,len(ids),24):
        cp=dest/f"{i:04}.npy"
        if cp.exists():
            parts.append(np.load(cp,allow_pickle=False));continue
        ims=[]
        for key in ids[i:i+24]:
            with Image.open(root/"images"/paths[key]) as im: ims.append(transform(im.convert("RGB")))
        a=encode(torch.stack(ims)).numpy()
        assert a.shape==(len(ims),512) and np.isfinite(a).all() and np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-5)
        with cp.with_suffix(".tmp").open("wb") as f: np.save(f,a)
        cp.with_suffix(".tmp").replace(cp)
        parts.append(a)
        if i%120==0: print(f"OpenCLIP {i+len(a)}/{len(ids)} elapsed={time.time()-t:.1f}s",flush=True)
np.savez_compressed("openclip_frozen_features.npz",paintings=ids,features=np.concatenate(parts,axis=0))
print("openclip features ready",len(ids),flush=True)

