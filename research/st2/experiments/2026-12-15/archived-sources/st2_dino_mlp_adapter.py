"""Train a matched rank-8 adapter in the final DINOv2 feed-forward block."""
from pathlib import Path
import json,argparse
import st2_masked_net as m
import st2_masked_net_stage2 as s
import st2_source_attention as sa
from st2_masked_net import torch,np,pd,F,nn,expit,logit,priors,KEYS,TARGET,SCENARIO

cached=np.load('st2_dino_qkv_cache.npz',allow_pickle=False)
order=pd.Index(cached['paintings']).get_indexer(m.ids)
assert (order>=0).all()
cls,qry,key,val=[torch.from_numpy(np.ascontiguousarray(cached[z][order])) for z in ('cls','q','k','v')]
ww=np.load('st2_dino_last_block.npz',allow_pickle=False)
class FinalDino(nn.Module):
    def __init__(self,rank):
        super().__init__()
        self.rank=rank
        self.weights={k.replace('blocks.11.',''):torch.tensor(w,dtype=torch.float32) for k,w in ww.items()}
        self.a=nn.Linear(384,8,bias=False)
        self.b=nn.Linear(8,384,bias=False)
        nn.init.zeros_(self.b.weight)
    def ln(self,x,p):
        return F.layer_norm(x,(384,),self.weights[p+'.weight'],self.weights[p+'.bias'],eps=1e-6)
    def lin(self,x,p):
        return F.linear(x,self.weights[p+'.weight'],self.weights[p+'.bias'])
    def forward(self,i):
        z=cls[i]; q=qry[i]; k=key[i].float(); v=val[i].float()
        z=z+self.lin(F.scaled_dot_product_attention(q[:,:,None,:],k,v).reshape(-1,384),'attn.proj')*self.weights['ls1.gamma']
        g=self.ln(z,'norm2')
        h=self.lin(F.gelu(self.lin(g,'mlp.fc1')),'mlp.fc2')
        residual=self.b(self.a(F.dropout(g,.12,self.training))) if self.rank else torch.zeros_like(h)
        z=z+(h+.30*residual)*self.weights['ls2.gamma']
        return self.ln(z,'norm')
class Stack(nn.Module):
    def __init__(self,rank,pr,d):
        super().__init__()
        self.backbone=FinalDino(rank)
        self.down=nn.Sequential(nn.Dropout(.27),nn.Linear(384,48),nn.LayerNorm(48),nn.SiLU())
        self.head=sa.AttentionNet(pr,d+48,len(m.lang),True)
    def forward(self,x,i,v,seen,c):
        h=self.down(self.backbone(i))
        return self.head(torch.cat([x,h],dim=1),v,seen,c)

def train_one(fit,s0,s1,v,pr,rank):
    i,a,ma,ca,_,(k,n)=sa.arrays(fit,s0,True)
    j,b,mb,cb,idx,_=sa.arrays(fit,s1)
    d=np.column_stack([v[l] for l in ('clip','siglip')])
    xx,yy=m.t(d[i]),m.t(d[j])
    pred={6:[],10:[]}
    for seed in (31,810):
        torch.manual_seed(seed); g=torch.Generator().manual_seed(seed)
        model=Stack(rank,pr,d.shape[1])
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.06)
        for e in range(1,11):
            model.train()
            for batch in torch.randperm(len(a),generator=g).split(96):
                z,im=model(xx[batch],i[batch],a[batch],ma[batch],ca[batch])
                nm=n[batch];km=k[batch]
                loss=((F.softplus(z)*nm-z*km).sum()+.32*(F.softplus(im)*nm-im*km).sum())/nm.sum()
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1)
                opt.step()
            if e in pred:
                model.eval()
                with torch.inference_mode():
                    data=[torch.sigmoid(model(yy[h],j[h],b[h],mb[h],cb[h])[0]).numpy()
                          for h in np.array_split(np.arange(len(b)),int(np.ceil(len(b)/96)))]
                    pred[e].append(np.concatenate(data))
    r=s1.targets[TARGET]
    ri=idx.get_indexer(pd.MultiIndex.from_frame(r[SCENARIO])); cj=r.target_language.map(m.li).to_numpy()
    assert (ri>=0).all()
    return {e:np.mean(o,axis=0)[ri,cj] for e,o in pred.items()}
def comp(fit,s0,s1,anchor,gate,f=None,dev=False):
    assert not set(fit.painting)&set(s1.targets.painting)
    v=m.prepare(fit);pr=priors(fit)[0].reindex(m.lang).to_numpy()
    rows=s1.targets[TARGET].copy()
    for k,r in [('frozen',0),('adapter',8)]:
        p=train_one(fit,s0,s1,v,pr,r)
        rows=rows.assign(**{f'{k}-{e}':z for e,z in p.items()})
    t=s1.triples if len(s1.triples) else s1.sources.merge(s1.targets,on=SCENARIO,validate='many_to_many')
    o=t.merge(rows,on=TARGET,validate='many_to_one')
    if dev:
        gold=m.groups.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor,on=KEYS['st2'],validate='one_to_one')
        assert len(o)==len(t)==2320 and o.painting.nunique()==83
    else:
        o=o.merge(gate.loc[gate.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'}),
              on=KEYS['st2']+['mask'],validate='one_to_one')
        assert len(o)==len(t)
    return o
def arms(o):
    a=m.lg(o.anchor); res={'anchor':o.anchor}
    for e in (6,10):
        z=m.lg(o[f'adapter-{e}']);u=m.lg(o[f'frozen-{e}'])
        for w in (.20,.40,.60):
            res[f'blend|{e}|{w}']=expit((1-w)*a+w*z)
            res[f'offset|{e}|{w}']=expit(a+w*(z-u))
    return res
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--anchor',default='ST2_Development_DINO_Adapte_0.69265.zip')
    p.add_argument('--anchor-score',default=.6926519750332601,type=float)
    p.add_argument('--oof',default='st2_dino_rank8_anchor_oof.csv.gz')
    a=p.parse_args()
    anchor=pd.read_csv(a.anchor).rename(columns={'p_positive':'anchor'})
    gate=pd.read_csv(a.oof)
    trsc=m.simulate(m.tr,4,139); tesc=m.simulate(m.tr,4,815); cv=[];outs=[]
    for f,b in m.folds.groupby('fold'):
        hold=set(b.painting);fit=m.tr.loc[~m.tr.painting.isin(hold)]
        o=comp(fit,m.subset(trsc,set(fit.painting)),m.subset(tesc,hold),anchor,gate,f)
        r=arms(o);cv.append({k:m.loss(o,v) for k,v in r.items()});outs.append(o.assign(fold=f))
        if a.oof=='st2_dino_rank8_anchor_oof.csv.gz': assert abs(cv[-1]['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][int(f)])<1e-8
        print(f,sorted(cv[-1].items(),key=lambda x:x[1])[:4],flush=True)
    av=pd.DataFrame(cv).mean().sort_values()
    ks=['anchor']+[min((k for k in av.index if k.startswith(p)),key=lambda k:av[k]) for p in ('blend','offset')]
    o=comp(m.tr,trsc,m.dev,anchor,gate,dev=True);r=arms(o)
    assert abs(m.loss(o,r['anchor'])-a.anchor_score)<1e-8
    p={'cv':[{k:f[k] for k in ks} for f in cv],'cv_mean':{k:float(av[k]) for k in ks},'dev':{k:m.loss(o,r[k]) for k in ks},
        'dev_ci95':{k:s.paired(o,r[k],r['anchor']) for k in ks[1:]},
        'standalone':{k:m.loss(o,o[k]) for k in o if k.startswith(('frozen-','adapter-'))}}
    print(json.dumps(p,indent=2),flush=True)
    Path('st2_dino_mlp_adapter_result.json').write_text(json.dumps(p,indent=2))
    o[KEYS['st2']+['source_p_positive','k','n']].assign(**{k:r[k] for k in ks[1:]}).to_csv('st2_dino_mlp_adapter_scored.csv',index=False)
    pd.concat([x[KEYS['st2']+['mask','fold']].assign(**{k:arms(x)[k] for k in ks}) for x in outs]).to_csv('st2_dino_mlp_adapter_oof.csv.gz',index=False)
if __name__=='__main__':main()
