"""Memory-bounded ST3 organizer-style CLIP logistic fallback, not ranked chain.
The model uses only images and target-language identifiers at inference.
"""
from pathlib import Path
import argparse,hashlib,json,os,resource,time
import numpy as np,pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F
from transformers import CLIPConfig,CLIPImageProcessor,CLIPVisionModelWithProjection
from research.data import KEYS,load_annotations,sentiment_groups
from research.st3.model import fit_logistic,language_matrix
from research.metrics import st3_scores
from research.submission import validate_zip,write_submission

PIN='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
MODEL='openai/clip-vit-base-patch32'
K=KEYS['st3']
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def image_bank(paths,root,model_dir,cache,threads,batch):
    cache.mkdir(parents=True,exist_ok=True)
    weights=model_dir/'pytorch_model.bin'
    manifest={'model':MODEL,'revision':PIN,'weight_sha256':sha(weights),'config_sha256':sha(model_dir/'config.json'),'preprocess_sha256':sha(model_dir/'preprocessor_config.json'),'torch':torch.__version__,'pillow':Image.__version__}
    assert manifest['weight_sha256']=='a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f'
    assert manifest['config_sha256']=='b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770'
    assert manifest['preprocess_sha256']=='910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd'
    tag=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    folder=cache/tag;folder.mkdir(exist_ok=True)
    images=sorted(set(paths));mapping={};pending=[]
    for n in images:
        z=folder/(sha(root/n)+'.npy')
        mapping[n]=z
        if not z.is_file():pending.append(n)
    if pending:
        torch.set_num_threads(threads);torch.set_num_interop_threads(1)
        conf=CLIPConfig.from_pretrained(model_dir,local_files_only=True)
        proc=CLIPImageProcessor.from_pretrained(model_dir,local_files_only=True)
        model=CLIPVisionModelWithProjection(conf.vision_config).eval()
        state=torch.load(weights,map_location='cpu',weights_only=True)
        vision={k:v for k,v in state.items() if k.startswith(('vision_model.','visual_projection.'))}
        # The original checkpoint has a persistent position_ids buffer which
        # some Transformers releases treat as nonpersistent.
        keys=model.state_dict()
        extra=set(vision)-set(keys); assert extra<= {'vision_model.embeddings.position_ids'},extra
        vision={k:v for k,v in vision.items() if k in keys}
        model.load_state_dict(vision,strict=True)
        del state,vision
        for i in range(0,len(pending),batch):
            names=pending[i:i+batch];ims=[]
            for n in names:
                with Image.open(root/n) as im:ims.append(im.convert('RGB'))
            with torch.inference_mode():
                v=F.normalize(model(**proc(images=ims,return_tensors='pt')).image_embeds,dim=-1).numpy()
            assert v.shape==(len(names),512) and np.isfinite(v).all()
            for n,x in zip(names,v):
                p=mapping[n]
                with p.with_suffix('.tmp').open('wb') as wr:np.save(wr,x)
                p.with_suffix('.tmp').replace(p)
            if i%128==0 or i+batch>=len(pending):print('CLIP',i+len(names),len(pending),flush=True)
    vec={n:np.load(z,allow_pickle=False) for n,z in mapping.items()}
    assert all(x.shape==(512,) and np.isfinite(x).all() and np.isclose(np.linalg.norm(x),1,atol=1e-5) for x in vec.values())
    manifest['images']=len(vec);manifest['new_images_encoded']=len(pending)
    return vec,manifest

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--phase',choices=['dev','test'],required=True);p.add_argument('--phase-csv',type=Path)
    p.add_argument('--extra-exclusion',type=Path,action='append',default=[])
    p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=6);p.add_argument('--batch',type=int,default=32)
    a=p.parse_args();started=time.monotonic();a.out.mkdir(parents=True,exist_ok=True)
    annotations=load_annotations(a.root)
    annotations['language']=annotations.language.replace({'arabic':'Arabic','chinese':'Chinese','english':'English'})
    train=sentiment_groups(annotations[annotations.split.eq('train')])
    phase=pd.read_csv(a.phase_csv or a.root/'phase_inputs'/a.phase/'st3_test.csv',keep_default_na=False)
    assert not phase.duplicated(K).any() and {'painting','language','image'}.issubset(phase)
    exclude=set(phase.painting)
    for csv in a.extra_exclusion:
        d=pd.read_csv(csv);assert 'painting' in d;exclude.update(d.painting)
    # Test identities, not image_id. Never learn from any supplied excluded painting.
    train=train[~train.painting.isin(exclude)].copy()
    assert not set(train.painting)&exclude
    assert len(train)>0
    if a.phase=='test':
        assert not set(phase.language)&{'English','Arabic','Chinese'}
    paths=annotations[annotations.split.eq('train')].drop_duplicates('painting').set_index('painting').image_name.str.strip()
    train['image']=train.painting.map(paths);assert train.image.notna().all()
    phase['image']=phase.image.str.strip()
    vocab={l:i for i,l in enumerate(sorted(train.language.unique()))}
    # No labels, captions or source votes are used to encode the images.
    bank,manifest=image_bank(set(train.image)|set(phase.image),a.root/'images',a.model_dir,a.cache,a.threads,a.batch)
    x=np.stack([bank[n] for n in train.image]);q=np.stack([bank[n] for n in phase.image])
    l=train.language.map(vocab).to_numpy(dtype=np.int64);ql=phase.language.map(vocab).fillna(len(vocab)).to_numpy(dtype=np.int64)
    # Verify sparse implementation of the organizer's dense feature design.
    onehot=np.eye(len(vocab))[l[:8]]
    dense=np.hstack([x[:8],onehot,(onehot[:,:,None]*x[:8,None,:]).reshape(8,-1)])
    assert np.array_equal(dense,language_matrix(x[:8],l[:8],len(vocab)).toarray())
    model=fit_logistic(x,l,train.k.to_numpy(),train.n.to_numpy(),len(vocab),42)
    pred=phase[K].assign(p_positive=model.predict_proba(language_matrix(q,ql,len(vocab)))[:,1].round(6))
    output=write_submission(a.out/'ST3_CLIP_Fallback.zip','st3',phase,{'predictions.csv':pred})
    validate_zip(output,'st3',phase)
    report={'encoder':manifest,'phase':a.phase,'train_paintings':int(train.painting.nunique()),'train_groups':len(train),'phase_rows':len(pred),'phase_paintings':int(phase.painting.nunique()),'target_languages':int(phase.language.nunique()),'sparse_model_iterations':int(model.n_iter_[0]),'phase_csv_sha256':sha(a.phase_csv or a.root/'phase_inputs'/a.phase/'st3_test.csv')}
    if a.phase=='dev':
        gold=sentiment_groups(annotations[annotations.split.eq('val')])
        z=pred.merge(gold[K+['k','n']],on=K,validate='one_to_one')
        assert len(z)==849 and z.painting.nunique()==85
        s=st3_scores(z)
        report.update(contrast=float(s['contrast']),log_loss_bits=float(s['log_loss']),contrast_paintings=len(s['by_painting']))
    report['elapsed_seconds']=round(time.monotonic()-started,2)
    report['max_rss_mib']=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)
    (a.out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
