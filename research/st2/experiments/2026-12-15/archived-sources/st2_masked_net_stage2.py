"""Second masked-net batch, selected using Train folds, evaluated against 0.69398."""
import st2_masked_net as m
from st2_masked_net import np,pd,torch,nn,F,Path,expit,logit,KEYS,SCENARIO,TARGET,priors,features,logistic_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import json

def xsem(fit):
    raw=np.load('clip_semantic_st2_features.npz',allow_pickle=False)
    q=pd.DataFrame(raw['features'],index=raw['paintings']).reindex(m.ids).to_numpy(dtype=np.float32)
    assert np.isfinite(q).all()
    idx=[m.ix[p] for p in sorted(fit.painting.unique())]
    u=StandardScaler().fit(q[idx])
    return u.transform(q).clip(-4,4)

class JointNet(nn.Module):
    def __init__(self,lang,p,img_n):
        super().__init__()
        self.register_buffer('prior',m.t(logit(p)))
        self.img=nn.Sequential(nn.Dropout(.18),nn.Linear(img_n,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.30),nn.Linear(64,lang+1))
        self.obs=nn.Sequential(nn.Linear(4*lang+4,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.24),nn.Linear(64,lang))
        self.gate=nn.Sequential(nn.Linear(4,20),nn.SiLU(),nn.Linear(20,1),nn.Sigmoid())
        self.bias=nn.Parameter(torch.zeros(lang))
        self.slope=nn.Parameter(torch.full((lang,),2.0))
    def forward(self,x,act,mask):
        n=mask.sum(1,keepdim=True).clamp_min(1)
        ctr=act.sum(1,keepdim=True)/n
        spread=(act.square().sum(1,keepdim=True)/n-ctr.square()).clamp_min(1e-6).sqrt()
        out=self.img(x)
        raw_im=(out[:,:-1]+out[:,-1:])*.40
        expected=(torch.sigmoid(self.prior+raw_im)-torch.sigmoid(self.prior))*mask
        err=act-expected
        center=err.sum(1,keepdim=True)/n
        context=torch.cat([ctr*4,center*4,spread*4,n/8],dim=1)
        z=torch.cat([act*4,err*4,expected*4,mask,context],dim=1)
        base=self.prior+raw_im+self.bias
        return base+center*self.slope+self.gate(context)*self.obs(z), self.prior+raw_im

def fit_joint(fit,s0,s1,v,pr,labels,aux):
    i,a,ms,_,(k,n)=m.prepare_masks(s0,pr,True)
    j,b,o,idx,_=m.prepare_masks(s1,pr)
    mat=np.column_stack([v[l] for l in labels])
    x,y=m.t(mat[i]),m.t(mat[j])
    pred={8:[],16:[]}
    for seed in (42,108,407):
        torch.manual_seed(seed)
        g=torch.Generator().manual_seed(seed)
        model=JointNet(len(m.lang),pr,mat.shape[1])
        opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.07)
        for it in range(1,17):
            model.train()
            for batch in torch.randperm(len(a),generator=g).split(256):
                sa=a[batch]; sm=ms[batch]
                # Mild robustness to sampling variation in the revealed vote fractions.
                noise=torch.randn(sa.shape,generator=g)*.045
                z,zi=model(x[batch],sa+noise*sm,sm)
                total=n[batch].sum()
                loss=((F.softplus(z)*n[batch]-z*k[batch]).sum()
                      +aux*(F.softplus(zi)*n[batch]-zi*k[batch]).sum())/total
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if it in pred:
                model.eval()
                with torch.inference_mode(): pred[it].append(torch.sigmoid(model(y,b,o)[0]).numpy())
    rows=s1.targets[TARGET]
    ri=idx.get_indexer(pd.MultiIndex.from_frame(rows[SCENARIO]));cj=rows.target_language.map(m.li).to_numpy()
    assert (ri>=0).all()
    return {fold:np.mean(vals,axis=0)[ri,cj] for fold,vals in pred.items()}

anchor=pd.read_csv('ST2_Development_Reseau_Masque_0.69398.zip').rename(columns={'p_positive':'anchor'})
def comp(fit,s0,s1,dev=False):
    pr,pool=priors(fit);pr=pr.reindex(m.lang)
    assert pr.notna().all() and not set(fit.painting)&set(s1.targets.painting)
    y=s1.targets[TARGET].copy()
    vs=m.prepare(fit)
    if not dev:
        x,q=features(s0,pr,pool),features(s1,pr,pool)
        a=logistic_matrix(x,m.lang)
        b=logistic_matrix(q,m.lang)
        reg=LogisticRegression(C=.03,max_iter=200)
        reg.fit(np.vstack([a,a]),np.repeat([1,0],len(a)),sample_weight=np.r_[x.k,x.n-x.k])
        control=m.nn_pred(fit,s0,s1,vs,pr.to_numpy(),('clip','siglip','dino'),(42,108,407))[10]
        y['anchor']=expit(.6*m.lg(reg.predict_proba(b)[:,1])+.4*m.lg(control))
    vs['semantic']=xsem(fit)
    for name,labels in [('legacy',('clip','siglip','dino')),('semantic',('clip','siglip','dino','semantic'))]:
        r=fit_joint(fit,s0,s1,vs,pr.to_numpy(),labels,.35)
        y=y.assign(**{f'{name}-{k}':p for k,p in r.items()})
    t=s1.triples if len(s1.triples) else s1.sources.merge(s1.targets,on=SCENARIO,validate='many_to_many')
    o=t.merge(y,on=TARGET,validate='many_to_one')
    if dev:
        gold=m.groups.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor,on=KEYS['st2'],validate='one_to_one')
        assert len(o)==len(t)==2320 and o.painting.nunique()==83
    return o

def arms(o):
    a=m.lg(o.anchor)
    ans={'anchor':o.anchor.to_numpy()}
    for v in ('legacy','semantic'):
        for e in (8,16):
            b=m.lg(o[f'{v}-{e}'])
            for w in (.2,.4,.65):
                ans[f'blend|{v}|{e}|{w}']=expit((1-w)*a+w*b)
                if v=='semantic':
                    c=m.lg(o[f'legacy-{e}'])
                    ans[f'offset|semantic|{e}|{w}']=expit(a+w*(b-c))
    return ans
def paired(o,p,q):
    d=m.vote_log_loss(o.k,o.n,p)-m.vote_log_loss(o.k,o.n,q)
    t=o.assign(delta=d).pivot(index='painting',columns=['target_language','source_language'],values='delta')
    a=t.values; b=np.random.default_rng(20261212).multinomial(len(a),np.ones(len(a))/len(a),6000)
    n=b@np.isfinite(a); sums=b@np.nan_to_num(a)
    av=np.divide(sums,n,out=np.full_like(sums,np.nan),where=n>0)
    labs=t.columns.get_level_values(0)
    return np.quantile(np.nanmean(np.column_stack([np.nanmean(av[:,labs==l],axis=1) for l in labs.unique()]),axis=1),[.025,.975]).tolist()

if __name__ == "__main__":
    s0=m.simulate(m.tr,12,42)
    s1=m.simulate(m.tr,4,815)
    cv=[]
    for f,b in m.folds.groupby('fold'):
        hold=set(b.painting)
        fit=m.tr.loc[~m.tr.painting.isin(hold)]
        o=comp(fit,m.subset(s0,set(fit.painting)),m.subset(s1,hold))
        cv.append({k:m.loss(o,p) for k,p in arms(o).items()})
        ref=[.6136803391019255,.7037508670769832,.639318292905096][int(f)]
        assert abs(cv[-1]['anchor']-ref)<1e-7,(f,cv[-1]['anchor'],ref)
        print(f,'anchor',ref,'best',sorted(cv[-1].items(),key=lambda x:x[1])[:4],flush=True)
    mean=pd.DataFrame(cv).mean().sort_values()
    keys=['anchor']+[min((k for k in mean.index if k.startswith(a)),key=lambda k:mean[k]) for a in ('blend','offset')]
    print('selected',[(k,mean[k]) for k in keys],flush=True)
    o=comp(m.tr,s0,m.dev,True);p=arms(o)
    assert abs(m.loss(o,p['anchor'])-.6939780185610678)<1e-8
    summary={'cv':[{k:v[k] for k in keys} for v in cv], 'cv_mean':{k:float(mean[k]) for k in keys}, 'dev':{k:m.loss(o,p[k]) for k in keys},'dev_ci95':{k:paired(o,p[k],p['anchor']) for k in keys[1:]},'dev_standalones':{k:m.loss(o,o[k]) for k in o if k.startswith(('legacy-','semantic-'))}}
    print(json.dumps(summary,indent=2),flush=True)
    Path('st2_masked_net_stage2_result.json').write_text(json.dumps(summary,indent=2))
    o[KEYS['st2']+['source_p_positive','k','n']].assign(**{k:p[k] for k in keys}).to_csv('st2_masked_net_stage2_scored.csv',index=False)
