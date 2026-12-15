"""Masked network trained to predict a distribution of target panel counts."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.special import expit
import st2_masked_net as m
import st2_source_attention as s
from st2_masked_net import torch,nn,F,KEYS,SCENARIO,TARGET,priors
from st2_continuous_posterior import tr,dev,allg,folds,subset,ci,score,lg,anchor,oof
from research.st2.model import simulate
K=KEYS['st2']; L=len(m.lang)

class Net(nn.Module):
    def __init__(self,pri,d):
        super().__init__()
        self.mean=s.AttentionNet(pri,d,L,True)
        self.spread=nn.Sequential(nn.Linear(d+3,32),nn.SiLU(),nn.Dropout(.25),nn.Linear(32,L))
        self.w=nn.Parameter(torch.zeros(L))
        self.gain=nn.Parameter(torch.zeros(L))
    def forward(self,x,p,ms,c):
        z,im=self.mean(x,p,ms,c)
        n=ms.sum(1,keepdim=True).clamp_min(1)
        avg=(p*ms).sum(1,keepdim=True)/n
        st=(p.square().mul(ms).sum(1,keepdim=True)/n-avg.square()).clamp_min(1e-6).sqrt()
        width=(self.gain+.18*self.spread(torch.cat([.25*x,avg,st,n/8],1))).sigmoid()*2.7+.15
        logits=torch.stack([z-width,z,z+width],-1)
        ww=torch.stack([self.w,torch.zeros_like(self.w)+1.0,self.w],-1).log_softmax(-1)
        return z,im,logits,ww
    def prob(self,x,p,ms,c,use):
        z,im,zz,w=self(x,p,ms,c)
        return (zz.sigmoid()*w.exp()).sum(-1) if use else z.sigmoid()
def train(fit,ts,v,use,fold):
    pr=priors(fit)[0].reindex(m.lang).to_numpy()
    ss=simulate(fit,12,277)
    i,a,sm,ca,_,(k,n)=s.arrays(fit,ss,True);j,b,tm,cb,keys,_=s.arrays(fit,ts,False)
    u=np.column_stack([v[l] for l in ('clip','siglip','dino')])
    x,y=m.t(u[i]),m.t(u[j])
    out={9:[],18:[]}
    for seed in (77,188,374):
        torch.manual_seed(seed);g=torch.Generator().manual_seed(seed)
        model=Net(pr,u.shape[1]); opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.065)
        for e in range(1,19):
            model.train()
            for q in torch.randperm(len(i),generator=g).split(256):
                nn=n[q];kk=k[q]
                z,im,zz,ww=model(x[q],a[q],sm[q],ca[q])
                si=((F.softplus(im)*nn-im*kk).sum()/nn.sum())
                if use:
                    p=(zz.sigmoid()*ww.exp()).sum(-1).clamp(1e-5,1-1e-5)
                    mi=-(kk*p.log()+(nn-kk)*torch.log1p(-p)).sum()/nn.sum()
                    count=-(ww+kk[...,None]*zz-nn[...,None]*F.softplus(zz)).logsumexp(-1).sum()/nn.sum()
                    loss=.62*mi+.38*count+.30*si
                else: loss=(F.softplus(z)*nn-z*kk).sum()/nn.sum()+.30*si
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if e in out:
                model.eval()
                with torch.inference_mode():out[e].append(model.prob(y,b,tm,cb,use).numpy())
    rows=ts.targets[TARGET].copy()
    row=keys.get_indexer(pd.MultiIndex.from_frame(rows[SCENARIO])); col=rows.target_language.map(m.li).to_numpy()
    assert (row>=0).all()
    print(fold,'mixture',use,'finished',flush=True)
    return {e:np.mean(q,0)[row,col] for e,q in out.items()}
def compare(fit,ts,f=None):
    assert not set(fit.painting)&set(ts.targets.painting)
    v=m.prepare(fit);q=ts.targets[TARGET].copy()
    for use in (False,True):
        a=train(fit,ts,v,use,f)
        q=q.assign(**{f'model-{int(use)}-{e}':p for e,p in a.items()})
    t=ts.triples if len(ts.triples) else ts.sources.merge(ts.targets,on=SCENARIO,validate='many_to_many')
    o=t.merge(q,on=TARGET,validate='many_to_one')
    if f is None:
        gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor,on=K,validate='one_to_one')
        assert len(o)==2320 and o.painting.nunique()==83
    else:
        a=oof.loc[oof.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        o=o.merge(a,on=K+['mask'],validate='one_to_one')
    assert len(o)==len(t)
    return o
def arms(o):
    z=lg(o.anchor);d={'anchor':o.anchor}
    for e in (9,18):
        p=lg(o[f'model-1-{e}']);q=lg(o[f'model-0-{e}'])
        for w in (.15,.35,.60):
            d[f'offset|{e}|{w}']=expit(z+w*(p-q))
            d[f'blend|{e}|{w}']=expit((1-w)*z+w*p)
            d[f'control|{e}|{w}']=expit((1-w)*z+w*q)
    return d

if __name__=='__main__':
    sc=simulate(tr,4,815); cv=[]; preds=[]
    for f,b in folds.groupby('fold'):
        hold=set(b.painting);o=compare(tr.loc[~tr.painting.isin(hold)],subset(sc,hold),f=f);d=arms(o)
        cv.append({k:score(o,p) for k,p in d.items()})
        assert abs(cv[-1]['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][int(f)])<1e-8
        preds.append(o[K+['mask']].assign(fold=f,**d));print(f,sorted(cv[-1].items(),key=lambda a:a[1])[:4],flush=True)
    mean=pd.DataFrame(cv).mean()
    keys=['anchor']+[min((k for k in mean.index if k.startswith(t+'|')),key=lambda k:mean[k]) for t in ('blend','offset','control')]
    selected=min(keys[1:3],key=lambda k:mean[k])
    print('locked before Development',selected,{k:float(mean[k]) for k in keys},flush=True)
    pd.concat(preds)[K+['mask','fold']+keys].to_csv('st2_count_mixture_oof.csv.gz',index=False)
    o=compare(tr,dev);p=arms(o);assert abs(score(o,p['anchor'])-.6926519750332601)<1e-8
    r={'selected':selected,'cv':[{k:c[k] for k in keys} for c in cv],'cv_mean':{k:float(mean[k]) for k in keys},'dev':{k:score(o,p[k]) for k in keys},'dev_ci95':{k:ci(o,p[k],p['anchor']) for k in keys[1:]}}
    Path('st2_count_mixture_result.json').write_text(json.dumps(r,indent=2))
    o[K+['k','n','source_p_positive']].assign(**{k:p[k] for k in keys[1:]}).to_csv('st2_count_mixture_scored.csv',index=False)
    print(json.dumps(r,indent=2),flush=True)
