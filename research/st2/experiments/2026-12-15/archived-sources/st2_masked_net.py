"""A supervised masked-language network on frozen artwork encoders, scored on official ST2."""
import json, os
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torch.nn import functional as F
from research.data import KEYS
from research.metrics import st2_scores,vote_log_loss
from research.st2.model import SCENARIO,TARGET,Scenarios,simulate,from_phase,priors,features,logistic_matrix
torch.set_num_threads(int(os.environ.get('NET_THREADS','2')))
torch.set_num_interop_threads(1)
root=Path('repo')
groups=pd.read_csv(root/'tables/multilingual/dataset_eligible_group_votes.csv')
tr=groups.query("split=='train'").copy()
phase=pd.read_csv(root/'phase_inputs/dev/st2_test.csv')
dev=from_phase(phase)
old=pd.read_csv('ST2_Development_Images_et_Votes_0.70135.zip').rename(columns={'p_positive':'anchor'})
folds=pd.read_csv(root/'results/original-st2/painting_folds.csv')
lang=sorted(tr.language.unique()); li={l:i for i,l in enumerate(lang)}
ids=sorted(set(tr.painting)|set(phase.painting)); ix={p:i for i,p in enumerate(ids)}
assert not set(tr.painting)&set(phase.painting)
views={}
for label,f in [('clip','openclip_frozen_features.npz'),('siglip','siglip2_frozen_features.npz'),('dino','dinov2_st2_features.npz')]:
    a=np.load(f,allow_pickle=False)
    views[label]=pd.DataFrame(a['features'],index=a['paintings']).reindex(ids).to_numpy(dtype='float32')
def prepare(fit):
    ii=np.array([ix[p] for p in sorted(fit.painting.unique())])
    result={}
    for label,v in views.items():
        ok=np.isfinite(v).all(1)
        vv=PCA(n_components=48,whiten=True,svd_solver='randomized',random_state=42)
        vv.fit(v[ii[ok[ii]]])
        z=np.zeros((len(v),48),np.float32)
        z[ok]=np.clip(vv.transform(v[ok]),-5,5)
        result[label]=z
    return result
def t(a):return torch.as_tensor(a,dtype=torch.float32)
def prepare_masks(s,pr,training=False):
    keys=pd.MultiIndex.from_frame(s.targets[SCENARIO].drop_duplicates().sort_values(SCENARIO))
    act=s.sources.pivot(index=SCENARIO,columns='source_language',values='source_p_positive').reindex(index=keys,columns=lang).to_numpy()
    seen=np.isfinite(act)
    a=np.nan_to_num(act-pr)
    im=np.array([ix[p] for p,m in keys])
    yz=None
    if training:
        k=s.targets.pivot(index=SCENARIO,columns='target_language',values='k').reindex(index=keys,columns=lang).fillna(0).to_numpy()
        n=s.targets.pivot(index=SCENARIO,columns='target_language',values='n').reindex(index=keys,columns=lang).fillna(0).to_numpy()
        assert not (seen & (n>0)).any()
        yz=(t(k),t(n))
    return im,t(a),t(seen),keys,yz

class Model(nn.Module):
    def __init__(self,n,d,pr):
        super().__init__()
        self.register_buffer('prior',t(logit(pr)))
        self.obs=nn.Sequential(nn.Linear(2*n+3,48),nn.SiLU(),nn.Dropout(.15),nn.Linear(48,n))
        self.im=nn.Sequential(nn.Dropout(.20),nn.Linear(d,56),nn.LayerNorm(56),nn.SiLU(),nn.Dropout(.25),nn.Linear(56,n+1)) if d else None
        self.bias=nn.Parameter(torch.zeros(n))
        self.slope=nn.Parameter(torch.ones(n)*2.0)
    def forward(self,x,a,m):
        ct=m.sum(dim=1,keepdim=True)
        center=a.sum(dim=1,keepdim=True)/ct.clamp(min=1)
        spread=(a.square().sum(dim=1,keepdim=True)/ct.clamp(min=1)-center.square()).clamp(min=1e-6).sqrt()
        z=torch.cat([4*a,m,4*center,4*spread,ct/8],dim=1)
        raw=self.prior+self.bias+center*self.slope+self.obs(z)*.5
        if self.im:
            q=self.im(x)
            raw=raw+.35*q[:,:-1]+.25*q[:,-1:]
        return raw

def nn_pred(fit,s0,s1,v,pr,labels,seeds):
    i,a,m,_,(k,n)=prepare_masks(s0,pr,True)
    j,b,o,idx,_=prepare_masks(s1,pr)
    mat=np.column_stack([v[l] for l in labels]) if labels else np.zeros((len(ids),0))
    x,y=t(mat[i]),t(mat[j])
    ans={10:[],24:[]}
    for seed in seeds:
        torch.manual_seed(seed)
        g=torch.Generator().manual_seed(seed)
        model=Model(len(lang),mat.shape[1],pr)
        opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.03)
        for step in range(1,25):
            model.train()
            for batch in torch.randperm(len(a),generator=g).split(256):
                z=model(x[batch],a[batch],m[batch])
                loss=((F.softplus(z)*n[batch]-z*k[batch]).sum()/n[batch].sum())
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step in ans:
                model.eval()
                with torch.inference_mode():ans[step].append(torch.sigmoid(model(y,b,o)).numpy())
    rr=s1.targets[TARGET].copy()
    ri=idx.get_indexer(pd.MultiIndex.from_frame(rr[SCENARIO]))
    assert (ri>=0).all()
    cj=rr.target_language.map(li).to_numpy()
    return {e:np.mean(vv,axis=0)[ri,cj] for e,vv in ans.items()}

def comp(fit,s0,s1,isdev=False):
    pr,pool=priors(fit);pr=pr.reindex(lang)
    assert pr.notna().all() and not set(fit.painting)&set(s1.targets.painting)
    b,q=features(s0,pr,pool),features(s1,pr,pool)
    X=logistic_matrix(b,lang)
    reg=LogisticRegression(C=.03,max_iter=200)
    reg.fit(np.vstack([X,X]),np.repeat([1,0],len(X)),sample_weight=np.r_[b.k,b.n-b.k])
    preds={'proxy':reg.predict_proba(logistic_matrix(q,lang))[:,1]}
    v=prepare(fit)
    for name,labels in [('votes',()),('legacy',('clip','siglip')),('all',('clip','siglip','dino'))]:
        res=nn_pred(fit,s0,s1,v,pr.to_numpy(),labels,(42,108,407))
        preds.update({f'{name}-{k}':u for k,u in res.items()})
    rr=s1.targets[TARGET].assign(**preds)
    tt=s1.triples if len(s1.triples) else s1.sources.merge(s1.targets,on=SCENARIO,validate='many_to_many')
    o=tt.merge(rr,on=TARGET,validate='many_to_one')
    if isdev:
        gold=groups.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(old,on=KEYS['st2'],validate='one_to_one')
        assert len(o)==len(tt)==2320
    return o
def lg(x):return logit(np.clip(x,.01,.99))
def loss(o,x):return st2_scores(o.assign(p_positive=x))['log_loss']
def arms(o,k):
    base=o[k].to_numpy()
    a=lg(base)
    rr={'anchor':base}
    for v in ('votes','legacy','all'):
        for e in (10,24):
            m=lg(o[f'{v}-{e}'])
            for w in (.2,.4):
                rr[f'blend|{v}|{e}|{w}']=expit((1-w)*a+w*m)
                if v=='all':
                    u=lg(o[f'legacy-{e}'])
                    rr[f'dino_offset|{e}|{w}']=expit(a+w*(m-u))
    return rr
def subset(sc,ids):
    return Scenarios(sc.sources.loc[sc.sources.painting.isin(ids)],sc.targets.loc[sc.targets.painting.isin(ids)],sc.triples)
if __name__ == "__main__":
    fit_masks=simulate(tr,12,42); hold_masks=simulate(tr,4,815)
    foldout=[]
    for f,b in folds.groupby('fold'):
        h=set(b.painting); fit=tr.loc[~tr.painting.isin(h)]
        print('start',f,flush=True)
        o=comp(fit,subset(fit_masks,set(fit.painting)),subset(hold_masks,h))
        foldout.append({k:loss(o,p) for k,p in arms(o,'proxy').items()})
        print(f,'proxy',foldout[-1]['anchor'],'leaders',sorted(foldout[-1].items(),key=lambda i:i[1])[:4],flush=True)
    means=pd.DataFrame(foldout).mean().sort_values()
    keys=['anchor']+[min((k for k in means.index if k.startswith(a)),key=lambda k:means[k]) for a in ('blend','dino_offset')]
    print('selected',[(k,means[k]) for k in keys],flush=True)
    o=comp(tr,fit_masks,dev,True); arm=arms(o,'anchor')
    assert abs(loss(o,arm['anchor'])-.7013515853712243)<1e-8
    def ci(p,q):
        d=vote_log_loss(o.k,o.n,p)-vote_log_loss(o.k,o.n,q)
        pivot=o.assign(delta=d).pivot(index='painting',columns=['target_language','source_language'],values='delta')
        a=pivot.to_numpy(); b=np.random.default_rng(20261212).multinomial(len(a),np.ones(len(a))/len(a),6000)
        n=b@np.isfinite(a); sums=b@np.nan_to_num(a)
        av=np.divide(sums,n,out=np.full_like(sums,np.nan),where=n>0)
        labs=pivot.columns.get_level_values(0)
        return np.quantile(np.nanmean(np.column_stack([np.nanmean(av[:,labs==l],axis=1) for l in labs.unique()]),axis=1),[.025,.975]).tolist()
    report={'cv':[{k:f[k] for k in keys} for f in foldout], 'cv_mean':{k:float(means[k]) for k in keys},'dev':{k:loss(o,arm[k]) for k in keys},'dev_ci95':{k:ci(arm[k],arm['anchor']) for k in keys[1:]},'dev_standalones':{k:loss(o,o[k]) for k in o if k.startswith(('votes-','legacy-','all-'))}}
    print(json.dumps(report,indent=2),flush=True)
    Path('st2_masked_net_result.json').write_text(json.dumps(report,indent=2))
    o[KEYS['st2']+['k','n','source_p_positive']].assign(**{k:arm[k] for k in keys}).to_csv('st2_masked_net_scored.csv',index=False)
