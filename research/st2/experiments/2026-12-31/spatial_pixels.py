"""Fresh image-level descriptors of visual composition, color and texture.

Image pixels are the only new input; no captions, outcomes or style directories.
All dimension reduction and scaling is fit on each outer training fold.
"""
import sys, argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter, sobel
from scipy.special import expit, logit
from sklearn.decomposition import PCA

HERE=Path(__file__).resolve().parent
# Reuse the matched grouped-binomial control from 30 December.
for p in (HERE.parent/'2026-12-30',HERE.parent/'beta_binomial'):
    if (p/'beta_binomial.py').exists(): sys.path.insert(0,str(p)); break
from beta_binomial import data,select,macro,visuals,encode,learn,BANK,F,T,S
from research.st2.model import simulate
OUT=Path('trial/spatial_pixels')
BLEND=.20

def descriptor(path):
    with Image.open(path) as src:
        im=ImageOps.exif_transpose(src).convert('RGB')
        ratio=np.log(im.width/im.height)
        im=im.resize((96,96),Image.Resampling.BILINEAR)
        rgb=np.asarray(im,dtype=np.float64)/255.
        hsv=np.asarray(im.convert('HSV'),dtype=np.float64)/255.
    grey=rgb@np.array([.299,.587,.114])
    hue=hsv[:,:,0]*2*np.pi
    sat=hsv[:,:,1]
    feat=[ratio]
    # Global and spatial chromatic/luminance statistics (3 x 3 blocks).
    channels=np.stack([grey,sat,hsv[:,:,2],rgb[:,:,0]-rgb[:,:,1],
                       rgb[:,:,2]-(rgb[:,:,0]+rgb[:,:,1])/2,
                       sat*np.cos(hue),sat*np.sin(hue)],axis=-1)
    for block in [channels]+[channels[i:i+32,j:j+32] for i in range(0,96,32) for j in range(0,96,32)]:
        feat.extend(block.mean((0,1)));feat.extend(block.std((0,1)))
    # Histogram of hue weighted by saturation, luminance and local contrast.
    feat.extend(np.histogram(hue,bins=12,range=(0,2*np.pi),weights=sat)[0]/(sat.sum()+1e-9))
    feat.extend(np.histogram(grey,bins=12,range=(0,1))[0]/grey.size)
    # Multi-scale spatial HOG plus gradient energy, local contrast and entropy.
    for sigma,grid in [(0.6,4),(2.0,2),(4.0,1)]:
        sm=gaussian_filter(grey,sigma)
        gx=sobel(sm,axis=1)/8;gy=sobel(sm,axis=0)/8
        mag=np.hypot(gx,gy);ang=np.arctan2(gy,gx)%np.pi
        steps=96//grid
        for i in range(0,96,steps):
            for j in range(0,96,steps):
                sl=np.s_[i:i+steps,j:j+steps];m=mag[sl]
                hist=np.histogram(ang[sl],bins=8,range=(0,np.pi),weights=m)[0]
                feat.extend(hist/(hist.sum()+1e-9));feat.extend([m.mean(),m.std()])
    # Rotation-invariant local binary pattern transition counts, multi-scale
    # residual energies, and radial spectral power.
    c=grey[2:-2,2:-2]
    for r in [1,2]:
        a=np.stack([grey[2+dy:94+dy,2+dx:94+dx]>=c for dy,dx in
                    [(-r,0),(-r,r),(0,r),(r,r),(r,0),(r,-r),(0,-r),(-r,-r)]],axis=-1)
        uniform=np.sum(a!=np.roll(a,1,axis=-1),axis=-1)<=2
        lbp=np.where(uniform,a.sum(-1),9)
        feat.extend(np.bincount(lbp.ravel(),minlength=10)/lbp.size)
    for sigma in [.7,1.5,3,6]:
        residual=grey-gaussian_filter(grey,sigma)
        feat.extend([np.abs(residual).mean(),residual.std()])
    spec=np.abs(np.fft.rfft2((grey-grey.mean())*np.outer(np.hanning(96),np.hanning(96))))**2
    radii=np.hypot(np.fft.fftfreq(96)[:,None],np.fft.rfftfreq(96)[None,:])
    sums=np.histogram(radii,bins=[0,.025,.05,.1,.2,.35,.72],weights=spec)[0]
    feat.extend(sums/(sums.sum()+1e-9))
    arr=np.asarray(feat);assert np.isfinite(arr).all()
    return arr

def extract(root,bank):
    paths={}
    for path in sorted(Path(root).rglob('*')):
        if path.suffix.lower() in ('.jpg','.jpeg','.png','.webp'):
            assert path.stem not in paths, path.stem
            paths[path.stem]=path
    ids=np.array(sorted(paths)); g=data()
    assert set(g.painting).issubset(paths),len(set(g.painting)-set(paths))
    a=np.array([descriptor(paths[i]) for i in ids])
    np.savez_compressed(bank,paintings=ids,x=a)
    print('Image descriptors',a.shape,flush=True)

def add_pixels(a,b,bank):
    with np.load(bank,allow_pickle=False) as d:
        ids=pd.Index(d['paintings']);x=d['x']
    i=ids.get_indexer(a.index);j=ids.get_indexer(b.index)
    assert min(i)>=0 and min(j)>=0
    mean=x[i].mean(0);std=x[i].std(0).clip(1e-6)
    xx=((x-mean)/std).clip(-6,6)
    pca=PCA(n_components=16,whiten=True,random_state=31,svd_solver='randomized').fit(xx[i])
    def append(z,k):
        addition=pd.DataFrame(pca.transform(xx[k]).clip(-4,4),index=z.index,columns=['pixel_%d'%i for i in range(16)])
        return pd.concat([z,addition],axis=1)
    return append(a,i),append(b,j)

def cv(bank,pixels):
    from dot_cv import prepare
    from refine import adjust
    g=data(); ftable=pd.read_csv(F); d=prepare()
    d['reference']=expit(adjust(d.f_scale.to_numpy(),.5,1,.5)+.2*np.tanh(d.f_surprise.to_numpy())*d.f_prior.to_numpy()).clip(.01,.99)
    train=simulate(g,8,139); hold=simulate(g,4,815); report=[]
    for f in range(3):
        names=set(ftable[ftable.fold.eq(f)].painting); fit=g[~g.painting.isin(names)]
        s=select(train,set(fit.painting));q=select(hold,names)
        assert not set(s.targets.painting)&set(q.targets.painting)
        sums=fit.groupby('language')[['k','n']].sum()
        prior=(sums.k+3.5)/(sums.n+5); langs=pd.Index(sorted(prior.index))
        a,b=visuals(np.sort(s.targets.painting.unique()),np.sort(q.targets.painting.unique()),bank)
        aa,bb=add_pixels(a,b,pixels)
        predictions={};iters={}
        for arm,x,z in [('control',a,b),('pixels',aa,bb)]:
            r,X,D,o=encode(s,prior,langs,x);t,Y,E,p=encode(q,prior,langs,z)
            w=macro(s).reindex(pd.MultiIndex.from_frame(r[T])).to_numpy(); assert np.isfinite(w).all()
            co,_,it=learn(X,D,o,r.k.to_numpy(),r.n.to_numpy(),w,'binomial',check=(f==0))
            predictions[arm]=(.001+.998*expit(p+Y@co)).clip(.01,.99);iters[arm]=it
        z=d[d.fold.eq(f)].merge(t[T].assign(**predictions),on=T,validate='many_to_one')
        assert len(z)==len(d[d.fold.eq(f)])
        w=z.w.to_numpy();y=(z.k/z.n).to_numpy()
        loss=lambda pp:float(-w@(y*np.log2(pp)+(1-y)*np.log2(1-pp)))
        a=z.reference.to_numpy();b=z.control.to_numpy();c=z.pixels.to_numpy()
        row={'fold':f,'paintings':int(z.painting.nunique()),'reference':loss(a),
             'control':loss(b),'pixels':loss(c),
             'control_blend':loss((1-BLEND)*a+BLEND*b),
             'pixels_blend':loss((1-BLEND)*a+BLEND*c),
             'pixels_offset':loss(expit(logit(a)+BLEND*(logit(c)-logit(b))).clip(.01,.99)),
             'iterations':iters}
        print(json.dumps(row),flush=True);report.append(row)
    assert abs(np.mean([r['reference'] for r in report])-.6456085250591584)<1e-10
    spec={'folds':report,'mean':{k:float(np.mean([r[k] for r in report])) for k in report[0] if k not in ('fold','paintings','iterations')},
          'promote_blend':all(r['pixels_blend']<min(r['reference'],r['control_blend']) for r in report),
          'promote_offset':all(r['pixels_offset']<r['reference'] and r['pixels']<r['control'] for r in report)}
    (OUT/'train.json').write_text(json.dumps(spec,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['extract','cv'])
    ap.add_argument('--images',default='images');ap.add_argument('--pixels',default=str(OUT/'pixels.npz'));ap.add_argument('--bank',default=BANK)
    args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.mode=='extract': extract(args.images,args.pixels)
    else:cv(args.bank,args.pixels)
