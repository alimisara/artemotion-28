"""Out-of-fold test of low-level artwork color and texture with fixed descriptors."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.sparse import csr_matrix,hstack
from scipy.special import expit
from st2_spline_transfer import learn,encode
from st2_continuous_posterior import tr,dev,allg,items,xi,lang,il,folds,subset,ci,score,lg,anchor,oof,views
from research.data import KEYS
from research.st2.model import SCENARIO,TARGET,simulate,priors
K=KEYS['st2']
def sample(im):
    A=np.array(im.convert('RGB').resize((128,128),Image.Resampling.LANCZOS))/255.
    H=np.array(im.convert('HSV').resize((128,128),Image.Resampling.NEAREST))/255.
    y=A@np.array([.2126,.7152,.0722]);sat=H[:,:,1];hue=H[:,:,0]*2*np.pi
    value=A.max(2); gx=np.diff(y,axis=1)[1:]; gy=np.diff(y,axis=0)[:,1:]
    mag=np.hypot(gx,gy); direction=np.arctan2(gy,gx)
    head=[np.log2(im.width/im.height)]
    for r in (y,sat,value,mag):
        head+=list(np.quantile(r,[.05,.25,.5,.75,.95]))+[r.mean(),r.std(),float((r<.10).mean()),float((r>.85).mean())]
    for v in (1,2,3,4):
        head += [(np.cos(v*hue)*sat).mean(),(np.sin(v*hue)*sat).mean(),(np.cos(2*v*direction)*mag).mean(),(np.sin(2*v*direction)*mag).mean()]
    for i in (0,1,2,3):
        for j in (0,1,2,3):
            z=np.s_[i*32:(i+1)*32,j*32:(j+1)*32]
            ar=A[z]; hh=hue[z]; ss=sat[z]; yy=y[z]
            head+=list(ar.mean((0,1)))+[yy.std(),ss.mean(),float((np.cos(hh)*ss).mean()),float((np.sin(hh)*ss).mean())]
    for scale in (2,4,8):
        blocks=y.reshape(128//scale,scale,128//scale,scale).mean((1,3))
        head += [np.abs(np.diff(blocks,axis=0)).mean(),np.abs(np.diff(blocks,axis=1)).mean(),blocks.std()]
    return head

if Path('st2_palette_features.npz').exists():
    bank=np.load('st2_palette_features.npz',allow_pickle=False)
    assert bank['paintings'].tolist()==items
    raw=bank['features']
else:
    imap=pd.read_csv('repo/annotations/artelingo28_train_val.csv',usecols=['painting','image_name']).drop_duplicates().set_index('painting').image_name
    assert imap.index.is_unique
    raw=[]
    for p in items:
        with Image.open(Path('repo/images')/imap[p]) as im:raw.append(sample(im))
    raw=np.array(raw);np.savez_compressed('st2_palette_features.npz',paintings=items,features=raw)
assert np.isfinite(raw).all()
def predict(fit,s,f=None):
    assert not set(fit.painting)&set(s.targets.painting)
    i=np.array([xi[x] for x in sorted(fit.painting.unique())])
    v=views(i)
    a=StandardScaler().fit(raw[i]).transform(raw).clip(-5,5)
    col=PCA(n_components=25,whiten=True,svd_solver='randomized',random_state=711).fit(a[i]).transform(a).clip(-4,4)
    pp,pool=priors(fit);trsc=simulate(fit,8,613)
    r,x,_=encode(trsc,pp,pool,v);q,y,_=encode(s,pp,pool,v)
    def aug(r,z,selected):
        c=col[r.painting.map(xi)]
        center=r.center.to_numpy()[:,None]
        d=np.column_stack([.4*c,.5*c*center])
        if selected:
            hot=np.eye(len(lang))[r.target_language.map(il)]
            smaller=c[:,:9]
            d=np.column_stack([d,(.19*hot[:,:,None]*smaller[:,None,:]).reshape(len(r),-1)])
        return hstack([z,csr_matrix(d)],format='csr')
    out=q[TARGET].copy()
    for reg in (.0025,.01):
        out[f'base-{reg}']=learn(x,y,r,reg)
        out[f'color-{reg}']=learn(aug(r,x,True),aug(q,y,True),r,reg)
    t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO,validate='many_to_many')
    o=t.merge(out,on=TARGET,validate='many_to_one')
    if f is None:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor,on=K,validate='one_to_one')
        assert len(o)==2320 and o.painting.nunique()==83
    else:
        z=oof.loc[oof.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        o=o.merge(z,on=K+['mask'],validate='one_to_one')
    assert len(o)==len(t)
    return o
def arms(o):
    a=lg(o.anchor); d={'anchor':o.anchor}
    for r in (.0025,.01):
        p=o[f'color-{r}'];q=o[f'base-{r}']
        for w in (.15,.35,.60):
            d[f'offset|{r}|{w}']=expit(a+w*(p-q))
            d[f'blend|{r}|{w}']=expit((1-w)*a+w*p)
            d[f'control|{r}|{w}']=expit((1-w)*a+w*q)
    return d
if __name__=='__main__':
    sc=simulate(tr,4,815); cv=[]; preds=[]
    for f,b in folds.groupby('fold'):
        hold=set(b.painting);o=predict(tr.loc[~tr.painting.isin(hold)],subset(sc,hold),f=f);d=arms(o)
        cv.append({k:score(o,p) for k,p in d.items()})
        assert abs(cv[-1]['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][int(f)])<1e-8
        preds.append(o[K+['mask']].assign(fold=f,**d));print(f,sorted(cv[-1].items(),key=lambda a:a[1])[:4],flush=True)
    mean=pd.DataFrame(cv).mean()
    keys=['anchor']+[min((k for k in mean.index if k.startswith(t+'|')),key=lambda k:mean[k]) for t in ('blend','offset','control')]
    selected=min(keys[1:3],key=lambda k:mean[k])
    print('locked before Development',selected,{k:float(mean[k]) for k in keys},flush=True)
    pd.concat(preds)[K+['mask','fold']+keys].to_csv('st2_palette_oof.csv.gz',index=False)
    o=predict(tr,dev);p=arms(o);assert abs(score(o,p['anchor'])-.6926519750332601)<1e-8
    r={'selected':selected,'cv':[{k:c[k] for k in keys} for c in cv],'cv_mean':{k:float(mean[k]) for k in keys},'dev':{k:score(o,p[k]) for k in keys},'dev_ci95':{k:ci(o,p[k],p['anchor']) for k in keys[1:]}}
    Path('st2_palette_result.json').write_text(json.dumps(r,indent=2))
    o[K+['k','n','source_p_positive']].assign(**{k:p[k] for k in keys[1:]}).to_csv('st2_palette_scored.csv',index=False)
    print(json.dumps(r,indent=2),flush=True)
