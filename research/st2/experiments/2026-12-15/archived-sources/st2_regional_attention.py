"""Test language-specific regional visual attention without accessing held-out labels to fit."""
from pathlib import Path
import argparse,json,os
import st2_masked_net as m
import st2_masked_net_stage2 as s
from st2_masked_net import np,pd,torch,nn,F,expit,logit,KEYS,SCENARIO,TARGET,priors,features,logistic_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

class SpatialJoint(s.JointNet):
    def __init__(self,lang,pr,base):
        super().__init__(lang,pr,base)
        self.base=base
        self.region=nn.Sequential(nn.LayerNorm(24),nn.Linear(24,32),nn.SiLU(),nn.Dropout(.2))
        self.key=nn.Linear(32,12)
        self.val=nn.Linear(32,lang)
        self.query=nn.Parameter(torch.randn(lang,12)*.3)
        self.loc=nn.Parameter(torch.zeros(lang,9))
        self.strength=nn.Parameter(torch.full((lang,),.15))
    def forward(self,x,act,mask):
        glob=x[:,:self.base]
        z,zi=super().forward(glob,act,mask)
        u=self.region(x[:,self.base:].reshape(-1,9,24))
        att=(torch.einsum('bpk,lk->blp',self.key(u),self.query)/3.46+self.loc).softmax(-1)
        region=(att*self.val(u).transpose(1,2)).sum(-1)
        d=self.strength*region
        return z+d,zi+d

def regions(fit):
    raw=np.load('dinov2_st2_spatial_features.npz',allow_pickle=False)
    order=pd.Index(raw['paintings']).get_indexer(m.ids)
    assert not (order<0).any()
    a=raw['patch_mean'][order]
    idx=[m.ix[p] for p in sorted(fit.painting.unique())]
    obj=PCA(n_components=24,whiten=True,svd_solver='randomized',random_state=79)
    obj.fit(a[idx].reshape(-1,384))
    return np.clip(obj.transform(a.reshape(-1,384)),-4,4).reshape(-1,9*24)

def fit_region(s0,s1,mat,pr,net):
    i,a,ms,_,(k,n)=m.prepare_masks(s0,pr,True)
    j,b,o,idx,_=m.prepare_masks(s1,pr)
    x,y=m.t(mat[i]),m.t(mat[j])
    pred={8:[],16:[]}
    for seed in (42,108,407):
        torch.manual_seed(seed); generator=torch.Generator().manual_seed(seed)
        model=net()
        opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.07)
        for it in range(1,17):
            model.train()
            for batch in torch.randperm(len(a),generator=generator).split(256):
                sa=a[batch]; sm=ms[batch]
                noise=torch.randn(sa.shape,generator=generator)*.045
                z,zi=model(x[batch],sa+noise*sm,sm)
                total=n[batch].sum()
                loss=((F.softplus(z)*n[batch]-z*k[batch]).sum()
                      +.35*(F.softplus(zi)*n[batch]-zi*k[batch]).sum())/total
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if it in pred:
                model.eval()
                with torch.inference_mode(): pred[it].append(torch.sigmoid(model(y,b,o)[0]).numpy())
    rows=s1.targets[TARGET];ri=idx.get_indexer(pd.MultiIndex.from_frame(rows[SCENARIO]));cj=rows.target_language.map(m.li).to_numpy()
    assert (ri>=0).all()
    return {f:np.mean(q,axis=0)[ri,cj] for f,q in pred.items()}

def model_probs(fit,s0,s1,dev,inc,pivot):
    pr,pool=priors(fit);pr=pr.reindex(m.lang)
    assert pr.notna().all() and not set(fit.painting)&set(s1.targets.painting)
    y=s1.targets[TARGET].copy()
    v=m.prepare(fit)
    v['semantic']=s.xsem(fit)
    z=np.column_stack([v[l] for l in ('clip','siglip','dino','semantic')])
    pp=pr.to_numpy()
    if not dev:
        x,q=features(s0,pr,pool),features(s1,pr,pool)
        a,b=logistic_matrix(x,m.lang),logistic_matrix(q,m.lang)
        reg=LogisticRegression(C=.03,max_iter=200)
        reg.fit(np.vstack([a,a]),np.repeat([1,0],len(a)),sample_weight=np.r_[x.k,x.n-x.k])
        ctl=m.nn_pred(fit,s0,s1,v,pp,('clip','siglip','dino'),(42,108,407))[10]
        y['anchor']=expit(.6*m.lg(reg.predict_proba(b)[:,1])+.4*m.lg(ctl))
    ctl=fit_region(s0,s1,z,pp,lambda: s.JointNet(len(m.lang),pp,z.shape[1]))
    local=fit_region(s0,s1,np.column_stack([z,regions(fit)]),pp,lambda:SpatialJoint(len(m.lang),pp,z.shape[1]))
    y=y.assign(**{f'control-{e}':f for e,f in ctl.items()},**{f'local-{e}':f for e,f in local.items()})
    # If Stage 2 promoted the blend, reproduce the corresponding same-fold anchor.
    if not dev and pivot in ('blend|semantic|8|0.4','blend|semantic|8|0.2','blend|semantic|8|0.65','blend|semantic|16|0.4','blend|semantic|16|0.2','blend|semantic|16|0.65'):
        _,_,epo,w=pivot.split('|');w=float(w)
        y['anchor']=expit((1-w)*m.lg(y.anchor)+w*m.lg(y[f'control-{epo}']))
    t=s1.triples if len(s1.triples) else s1.sources.merge(s1.targets,on=SCENARIO,validate='many_to_many')
    o=t.merge(y,on=TARGET,validate='many_to_one')
    if dev:
        gold=m.groups.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(inc,on=KEYS['st2'],validate='one_to_one')
        assert len(o)==len(t)==2320 and o.painting.nunique()==83
    return o

def score_preds(o):
    a=m.lg(o.anchor); d={'anchor':o.anchor.to_numpy()}
    for e in (8,16):
        c=m.lg(o[f'control-{e}']);l=m.lg(o[f'local-{e}'])
        for w in (.2,.4,.6):
            d[f'blend|{e}|{w}']=expit((1-w)*a+w*l)
            d[f'regional_offset|{e}|{w}']=expit(a+w*(l-c))
    return d

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--anchor',default='ST2_Development_Reseau_Masque_0.69398.zip')
    p.add_argument('--anchor-score',default=.6939780185610678,type=float)
    p.add_argument('--anchor-cv-blend',default='')
    q=p.parse_args()
    inc=pd.read_csv(q.anchor).rename(columns={'p_positive':'anchor'})
    s0=m.simulate(m.tr,12,42); s1=m.simulate(m.tr,4,815)
    cv=[]
    out=[]
    for f,b in m.folds.groupby('fold'):
        hold=set(b.painting); fit=m.tr.loc[~m.tr.painting.isin(hold)]
        o=model_probs(fit,m.subset(s0,set(fit.painting)),m.subset(s1,hold),False,inc,q.anchor_cv_blend)
        pp=score_preds(o)
        ref=[.6136803391019255,.7037508670769832,.639318292905096][int(f)]
        if not q.anchor_cv_blend:assert abs(m.loss(o,o.anchor)-ref)<1e-7
        cv.append({k:m.loss(o,p) for k,p in pp.items()})
        out.append(o.assign(fold=f))
        print(f,'anchor',cv[-1]['anchor'],'best',sorted(cv[-1].items(),key=lambda x:x[1])[:4],flush=True)
    mean=pd.DataFrame(cv).mean().sort_values()
    keys=['anchor']+[min((k for k in mean.index if k.startswith(a)),key=lambda k:mean[k]) for a in ('blend','regional_offset')]
    print('selected',[(k,mean[k]) for k in keys],flush=True)
    o=model_probs(m.tr,s0,m.dev,True,inc,q.anchor_cv_blend); pp=score_preds(o)
    assert abs(m.loss(o,pp['anchor'])-q.anchor_score)<1e-8
    report={'anchor_zip':q.anchor,'cv':[{k:f[k] for k in keys} for f in cv],'cv_mean':{k:float(mean[k]) for k in keys},'dev':{k:m.loss(o,pp[k]) for k in keys},'dev_ci95':{k:s.paired(o,pp[k],pp['anchor']) for k in keys[1:]}}
    print(json.dumps(report,indent=2),flush=True)
    Path('st2_regional_attention_result.json').write_text(json.dumps(report,indent=2))
    o[KEYS['st2']+['source_p_positive','k','n']].assign(**{k:pp[k] for k in keys[1:]}).to_csv('st2_regional_attention_scored.csv',index=False)
    pd.concat(out).to_csv('st2_regional_attention_oof.csv.gz',index=False)

if __name__=='__main__':main()
