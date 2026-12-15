"""OpenCLIP semantic prompt features, with a verification against the existing image cache."""
from pathlib import Path
import sys,json,os,time
import numpy as np,pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
h=Path('checkpoints/clip')
sys.path.insert(0,str(h))
from tokenizer import SimpleTokenizer
torch.set_num_threads(5)
torch.set_num_interop_threads(1)
cfg=json.loads((h/'open_clip_config.json').read_text())
means=torch.tensor(cfg['preprocess_cfg']['mean'])[None,:,None,None]
stds=torch.tensor(cfg['preprocess_cfg']['std'])[None,:,None,None]
w={}
with safe_open(h/'open_clip_model.safetensors',framework='pt',device='cpu') as hf:
    for k in hf.keys():w[k]=hf.get_tensor(k).float()
def ln(x,prefix):return F.layer_norm(x,(x.shape[-1],),w[prefix+'.weight'],w[prefix+'.bias'])
def lin(x,prefix):return F.linear(x,w[prefix+'.weight'],w[prefix+'.bias'])
def block(x,prefix,causal):
    for i in range(12):
        a=f'{prefix}transformer.resblocks.{i}.'
        y=ln(x,a+'ln_1');dim=x.shape[-1];heads=dim//64
        q,k,v=F.linear(y,w[a+'attn.in_proj_weight'],w[a+'attn.in_proj_bias']).view(len(x),x.shape[1],3,heads,64).permute(2,0,3,1,4)
        attn=F.scaled_dot_product_attention(q,k,v,is_causal=causal).transpose(1,2).reshape_as(x)
        x=x+lin(attn,a+'attn.out_proj')
        y=lin(ln(x,a+'ln_2'),a+'mlp.c_fc')
        x=x+lin(F.gelu(y),a+'mlp.c_proj')
    return x
def encimage(x):
    x=F.conv2d(x,w['visual.conv1.weight'],stride=32).flatten(2).transpose(1,2)
    x=torch.cat([w['visual.class_embedding'].expand(len(x),1,-1),x],dim=1)+w['visual.positional_embedding']
    x=block(ln(x,'visual.ln_pre'),'visual.',False)
    return F.normalize(ln(x[:,0],'visual.ln_post')@w['visual.proj'],dim=-1)
def enctext(items):
    tokens=SimpleTokenizer()(items)
    x=w['token_embedding.weight'][tokens]+w['positional_embedding']
    x=ln(block(x,'',True),'ln_final')
    return F.normalize(x[torch.arange(len(x)),tokens.argmax(-1)]@w['text_projection'],dim=-1)
def loadim(path):
    with Image.open(path) as im:
        im=im.convert('RGB')
        a,b=im.size; size=(224,int(224*b/a)) if a<b else (int(224*a/b),224)
        im=im.resize(size,Image.Resampling.BICUBIC)
        a,b=im.size; x=int(round((a-224)/2)); y=int(round((b-224)/2))
        return np.asarray(im.crop((x,y,x+224,y+224)),dtype='float32')/255.
def input_batch(names,p):
    x=torch.from_numpy(np.stack([loadim(Path('repo/images')/p[n]) for n in names])).permute(0,3,1,2)
    return (x-means)/stds
a=np.load('openclip_frozen_features.npz',allow_pickle=False)
oldids=a['paintings'].tolist(); bank=a['features'].astype('float32')
g=pd.read_csv('repo/tables/multilingual/dataset_eligible_group_votes.csv')
phase=pd.read_csv('repo/phase_inputs/dev/st2_test.csv')
ids=sorted(set(g.query("split=='train'").painting)|set(phase.painting))
p=pd.read_csv('repo/annotations/artelingo28_train_val.csv',usecols=['painting','image_name']).drop_duplicates().set_index('painting').image_name.to_dict()
clazz=[
 'joy and delight','calm and contentment','excitement and energy','awe and wonder','beauty and harmony','affection and tenderness',
 'sadness and grief','fear and threat','anger and conflict','disgust and repulsion','unease and anxiety','loneliness and isolation',
 'a sunny pastoral landscape','a serene natural landscape','rough seas and storms','an urban street or buildings',
 'people enjoying a celebration','a quiet interior or domestic scene','a portrait of a person','a religious scene or sacred ritual',
 'a scene of battle or violence','a funeral or mourning','a group of people working','children or family life',
 'still life with objects or flowers','animals or wildlife','an abstract composition','geometric shapes and patterns',
 'bright vivid warm colors','cool muted sombre colors','soft light and gentle shadows','dramatic light and deep shadows',
 'a crowded and chaotic composition','a simple and balanced composition',
]
templates=['a painting depicting {}','an artwork evoking {}','a visual artwork with {}']
texts=[f.format(c) for c in clazz for f in templates]
with torch.inference_mode():
    check=np.linspace(0,len(oldids)-1,12).astype(int)
    out=encimage(input_batch([oldids[i] for i in check],p)).numpy()
    cos=(out*bank[check]).sum(1)
    print('checkpoint agreement',cos.min(),cos.mean(),flush=True)
    if cos.min()>.995:
        print('reusing validated image embeddings',flush=True)
        j={n:i for i,n in enumerate(oldids)}
        found=np.array([n in j for n in ids])
        image=np.empty((len(ids),512),dtype='float32')
        image[found]=bank[[j[n] for n in ids if n in j]]
        missing=np.where(~found)[0]
        for ii in np.array_split(missing,max(1,int(np.ceil(len(missing)/24)))):
            if len(ii):image[ii]=encimage(input_batch([ids[i] for i in ii],p)).numpy()
    else:
        print('cached checkpoint differs; extracting matched image embeddings',flush=True)
        bundles=[]
        for i in range(0,len(ids),24):
            bundles.append(encimage(input_batch(ids[i:i+24],p)).numpy())
            if i%240==0: print(i+24,len(ids),flush=True)
        image=np.vstack(bundles)
    z=torch.cat([enctext(texts[i:i+24]) for i in range(0,len(texts),24)])
    z=F.normalize(z.view(len(clazz),len(templates),-1).mean(1),dim=-1).numpy()
    sim=image@z.T
    sim-=sim.mean(1,keepdims=True)
    assert np.isfinite(sim).all() and sim.shape==(len(ids),len(clazz))
    np.savez_compressed('clip_semantic_st2_features.npz',paintings=ids,features=sim,concepts=clazz)
    print('saved',sim.shape,flush=True)
