"""Learning which revealed language votes to trust, with count-aware uncertainty."""
import json, argparse
from pathlib import Path
import st2_masked_net as m
import st2_masked_net_stage2 as s
from st2_masked_net import np,pd,torch,nn,F,expit,logit,KEYS,TARGET,SCENARIO,priors
from research.st2.model import Scenarios

class AttentionNet(nn.Module):
    def __init__(self,prior,d,L,use_conf):
        super().__init__()
        self.L=L;self.use_conf=use_conf
        self.register_buffer('lp',m.t(logit(prior)))
        self.visual=nn.Sequential(nn.Dropout(.20),nn.Linear(d,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.30))
        self.pic=nn.Linear(64,L+1)
        self.source=nn.Parameter(torch.randn(L,12)*.14)
        self.target=nn.Parameter(torch.randn(L,12)*.14)
        self.interact=nn.Linear(64,12)
        self.pre=nn.Sequential(nn.Linear(12+5,24),nn.LayerNorm(24),nn.SiLU())
        self.key=nn.Linear(24,6)
        self.val=nn.Linear(24,2)
        self.query=nn.Linear(12,6)
        self.level=nn.Sequential(nn.Linear(12+6,24),nn.SiLU(),nn.Dropout(.20),nn.Linear(24,1))
        self.base=nn.Parameter(torch.zeros(L))
        self.weight=nn.Parameter(torch.ones(L)*2)
    def forward(self,x,p,ms,c):
        N=len(x);L=self.L
        hi=self.visual(x)
        visual=self.pic(hi)
        iv=self.lp+.32*visual[:,:-1]+.18*visual[:,-1:]
        err=(p-iv.sigmoid())*ms
        resid=(p-self.lp.sigmoid())*ms
        sz=ms.sum(1,keepdim=True).clamp_min(1)
        cr=c if self.use_conf else torch.zeros_like(c)
        z=torch.cat([self.source.expand(N,L,12),torch.stack((4*resid,4*err,p,iv.sigmoid(),cr),-1)],-1)
        h=self.pre(z)
        key=self.key(h);val=self.val(h)
        q=self.query(self.target[None]+.25*self.interact(hi)[:,None])
        att=(q@key.transpose(1,2))*(6**-.5)
        if self.use_conf: att=att + .30*cr[:,None]
        att=att.masked_fill(ms[:,None]==0,-1e4).softmax(-1)
        mae=(att@err[:,:,None]).squeeze(-1)
        avg=(err.sum(1,keepdim=True)/sz).expand(-1,L)
        v=att@val
        spread=(err.square().sum(1,keepdim=True)/sz).sqrt().expand(-1,L)
        context=torch.cat([self.target.expand(N,L,12),v,
            torch.stack((mae*4,avg*4,spread*4,(sz/8).expand(-1,L)),-1)],-1)
        out=iv+self.base+.60*self.weight*mae+.40*self.weight*avg+.30*self.level(context).squeeze(-1)
        return out,iv

def confidence(fit,sources):
    # Learn typical annotation counts with the fraction only. In particular,
    # 0 or 1 does not tell us how many votes were cast.
    q=fit.assign(fr=fit.p_positive.round(6))
    agg=q.groupby(['language','fr']).n.agg(['sum','count'])
    pool=q.groupby('fr').n.mean()
    lmn=q.groupby('language').n.mean()
    r=sources[['source_language','source_p_positive']].copy()
    r['fr']=r.source_p_positive.round(6)
    k=pd.MultiIndex.from_arrays([r.source_language,r.fr])
    v=agg.reindex(k).fillna(0)
    base=r.fr.map(pool).fillna(r.source_language.map(lmn)).fillna(q.n.mean()).to_numpy()
    return ((v['sum'].to_numpy()+6*base)/(v['count'].to_numpy()+6))
def arrays(fit,sc,train=False):
    ip,a,mask,idx,labels=m.prepare_masks(sc,np.zeros(len(m.lang)),train)
    z=sc.sources.assign(conf=confidence(fit,sc.sources))
    v=z.pivot(index=SCENARIO,columns='source_language',values='conf').reindex(index=idx,columns=m.lang)
    c=np.clip(np.log(v.to_numpy()/5),-1.3,1.3)
    return ip,a,mask,m.t(np.nan_to_num(c)),idx,labels

def fit_model(fit,s0,s1,vs,pr,config):
    i,a,ma,ca,_,(k,n)=arrays(fit,s0,True)
    j,b,mb,cb,idx,_=arrays(fit,s1)
    mat=np.column_stack([vs[l] for l in ('clip','siglip','dino')])
    x,y=m.t(mat[i]),m.t(mat[j])
    ans={8:[],14:[]}
    for seed in (42,108,407):
        torch.manual_seed(seed);g=torch.Generator().manual_seed(seed)
        model=AttentionNet(pr,mat.shape[1],len(m.lang),config)
        opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.06)
        for e in range(1,15):
            model.train()
            for batch in torch.randperm(len(a),generator=g).split(256):
                z,im=model(x[batch],a[batch],ma[batch],ca[batch])
                nm=n[batch];km=k[batch]
                f=(F.softplus(z)*nm-z*km).sum()
                f=f+.25*(F.softplus(im)*nm-im*km).sum()
                opt.zero_grad(set_to_none=True);(f/nm.sum()).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2)
                opt.step()
            if e in ans:
                model.eval()
                with torch.inference_mode(): ans[e].append(torch.sigmoid(model(y,b,mb,cb)[0]).numpy())
    rr=s1.targets[TARGET]
    ri=idx.get_indexer(pd.MultiIndex.from_frame(rr[SCENARIO]));cj=rr.target_language.map(m.li).to_numpy()
    assert (ri>=0).all()
    return {e:np.mean(a,axis=0)[ri,cj] for e,a in ans.items()}

def comp(fit,s0,s1,f=None,isdev=False):
    assert not set(fit.painting)&set(s1.targets.painting)
    v=m.prepare(fit);pr=priors(fit)[0].reindex(m.lang).to_numpy()
    assert np.isfinite(pr).all()
    rr=s1.targets[TARGET].copy()
    for label,conf in [('uniform',False),('reliable',True)]:
        q=fit_model(fit,s0,s1,v,pr,conf)
        rr=rr.assign(**{f'{label}-{k}':x for k,x in q.items()})
    tt=s1.triples if len(s1.triples) else s1.sources.merge(s1.targets,on=SCENARIO,validate='many_to_many')
    out=tt.merge(rr,on=TARGET,validate='many_to_one')
    if isdev:
        gold=m.groups.query("split=='val'").rename(columns={'language':'target_language'})
        out=out.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        out=out.merge(anchor,on=KEYS['st2'],validate='one_to_one')
        assert len(out)==len(tt)==2320 and out.painting.nunique()==83
    else:
        go=gate.loc[gate.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        pred=len(out)
        out=out.merge(go,on=KEYS['st2']+['mask'],validate='one_to_one')
        assert len(out)==pred==len(go)
    return out

def arms(o):
    a=m.lg(o.anchor);ans={'anchor':o.anchor.to_numpy()}
    for e in (8,14):
        z=m.lg(o[f'reliable-{e}']);u=m.lg(o[f'uniform-{e}'])
        for w in (.2,.4,.6):
            ans[f'blend|{e}|{w}']=expit((1-w)*a+w*z)
            ans[f'offset|{e}|{w}']=expit(a+w*(z-u))
    return ans

def main():
    global anchor,gate
    p=argparse.ArgumentParser()
    p.add_argument('--anchor',default='ST2_Development_Reseau_Masque_Poids_Adaptatif_0.69322.zip')
    p.add_argument('--anchor-score',default=.6932202408789294,type=float)
    args=p.parse_args()
    anchor=pd.read_csv(args.anchor).rename(columns={'p_positive':'anchor'})
    gate=pd.read_csv('st2_adaptive_gate_oof.csv.gz')
    s0=m.simulate(m.tr,12,42);sv=m.simulate(m.tr,4,815)
    cv=[];outs=[]
    for f,b in m.folds.groupby('fold'):
        hold=set(b.painting); fit=m.tr.loc[~m.tr.painting.isin(hold)]
        o=comp(fit,m.subset(s0,set(fit.painting)),m.subset(sv,hold),f=f)
        cv.append({k:m.loss(o,p) for k,p in arms(o).items()})
        assert abs(cv[-1]['anchor']-[.6086327850985142,.7012410435672096,.6341768652449263][int(f)])<1e-7
        print(f,'anchor',cv[-1]['anchor'],'top',sorted(cv[-1].items(),key=lambda q:q[1])[:4],flush=True)
        outs.append(o.assign(fold=f))
    mean=pd.DataFrame(cv).mean().sort_values()
    ks=['anchor']+[min((k for k in mean.index if k.startswith(t)),key=lambda k:mean[k]) for t in ('blend','offset')]
    print('selected',[(k,mean[k]) for k in ks],flush=True)
    o=comp(m.tr,s0,m.dev,isdev=True);p=arms(o)
    assert abs(m.loss(o,o.anchor)-args.anchor_score)<1e-8
    r={'anchor_zip':args.anchor,'cv':[{k:f[k] for k in ks} for f in cv],
       'cv_mean':{k:float(mean[k]) for k in ks},'dev':{k:m.loss(o,p[k]) for k in ks},
       'dev_ci95':{k:s.paired(o,p[k],p['anchor']) for k in ks[1:]},
       'single_dev':{k:m.loss(o,o[k]) for k in o if k.startswith(('uniform-','reliable-'))}}
    print(json.dumps(r,indent=2))
    Path('st2_source_attention_result.json').write_text(json.dumps(r,indent=2))
    o[KEYS['st2']+['source_p_positive','k','n']].assign(**{k:p[k] for k in ks[1:]}).to_csv('st2_source_attention_scored.csv',index=False)
    pd.concat(outs).to_csv('st2_source_attention_oof.csv.gz',index=False)
if __name__=='__main__':main()
