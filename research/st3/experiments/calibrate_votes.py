"""Per-painting affine calibration preserves cross-language Pearson."""
from pathlib import Path
from zipfile import ZipFile
import json
from research.data import load_annotations
from research.metrics import st3_scores
from research.submission import write_submission,validate_zip
src=Path(__file__).with_name('extra_train_votes.py').read_text(encoding='utf-8')
# Refit only the Train-selected model and its control, with identical folds.
exec(src.split('O={nm:')[0])
report=json.loads((out/'report_extra_votes.json').read_text())
key,w=report['selection'],report['weight']
bs=np.zeros_like(K); ps=np.zeros_like(K)
for k in range(4):
    tf=valid&(fold!=k); hf=valid&(fold==k)
    f,*params=cfg['sig_control']
    b=fit(F[f][tf],F[f][hf],K[tf],N[tf],*params)
    f,*params=cfg[key]
    p=fit(F[f][tf],F[f][hf],K[tf],N[tf],*params)
    bs[hf]=b
    ps[hf]=(1-w)*b+w*p
    print('fold',k,flush=True)
def warp(pred, ref, mask, rho, theta, gain):
    n=np.maximum(1,mask.sum(1,keepdims=True))
    pm=(pred*mask).sum(1,keepdims=True)/n
    rm=(ref*mask).sum(1,keepdims=True)/n
    dr=(ref-rm)*mask; dp=(pred-pm)*mask
    drstd=np.sqrt((dr**2).sum(1,keepdims=True)/n)
    dpstd=np.sqrt((dp**2).sum(1,keepdims=True)/n)
    center=np.clip(rho*rm+(1-rho)*pm,.02,.98)
    pos=np.maximum(1e-12,dp.max(1,keepdims=True)); neg=np.maximum(1e-12,-dp.min(1,keepdims=True))
    scale=np.minimum(np.minimum((.99-center)/pos,(center-.01)/neg),gain*((1-theta)+theta*drstd/np.maximum(1e-9,dpstd)))
    return center+scale*dp
def mloss(q,Y,mask):
    q=np.clip(q,.01,.99)
    loss=-(Y*np.log2(q)+(1-Y)*np.log2(1-q))
    counts=mask.sum(0); use=counts>=20
    return float(((loss*mask).sum(0)[use]/counts[use]).mean())
Y=pt[valid]; mk=N[valid]>=5
b,p=bs[valid],ps[valid]
opt=[(mloss(p,Y,mk),'none',0,1.)]
for rho in (0,.25,.5,.75,1.):
 for theta in (0,.5,1.):
  for gain in (.55,.7,.85,1.,1.15,1.3,1.5):
   opt.append((mloss(warp(p,b,mk,rho,theta,gain),Y,mk),rho,theta,gain))
opt.sort(key=lambda x:x[0])
new_train,rho,theta,k=opt[0]
print('train base/raw/calibrated',mloss(b,Y,mk),mloss(p,Y,mk),new_train,'selection',rho,theta,k,flush=True)
with ZipFile(report['candidate_zip']) as z:
    raw=pd.read_csv(z.open('predictions.csv'))
raw=dv[keys].merge(raw,on=keys,validate='one_to_one').p_positive.to_numpy()
mask=np.zeros_like(K,dtype=bool); mask[pde,lde]=True
pf=np.zeros_like(K); bf=np.zeros_like(K)
pf[pde,lde]=raw; bf[pde,lde]=g.orig
if rho=='none':
    q=raw
else:
    q=warp(pf,bf,mask,rho,theta,k)[pde,lde]
raw_score=st3_scores(g.assign(p_positive=raw)); new_score=st3_scores(g.assign(p_positive=q))
np.testing.assert_allclose(raw_score['by_painting'],new_score['by_painting'],rtol=1e-12,atol=1e-12)
v=dict(params=[rho,theta,k],oof_raw_loss=mloss(p,Y,mk),oof_cal_loss=new_train,dev_raw_loss=float(raw_score['log_loss']),
       dev_cal_loss=float(new_score['log_loss']),dev_contrast=float(new_score['contrast']))
if new_score['log_loss']<raw_score['log_loss']:
    path=out/'ST3_Development_Votes_Train_Calibres.zip'
    write_submission(path,'st3',dv,{'predictions.csv':g[keys].assign(p_positive=q)})
    validate_zip(path,'st3',dv)
    with ZipFile(path) as z:
        again=pd.read_csv(z.open('predictions.csv')).merge(g[keys+['k','n']],validate='one_to_one',on=keys)
    assert np.isclose(st3_scores(again)['contrast'],new_score['contrast'],atol=1e-12)
    v['candidate_zip']=str(path)
(out/'report_calibrated.json').write_text(json.dumps(v,indent=2))
print(json.dumps(v,indent=2))
