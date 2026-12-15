"""ST2: use supervision from the eight official Train emotion categories, without altering inference inputs."""
from pathlib import Path
import json
import st2_masked_net as m
from st2_masked_net import np,pd,torch,nn,F,expit,KEYS,TARGET,SCENARIO,priors
from research.data import POSITIVE,NEGATIVE
from st2_masked_net_stage2 import paired

emotions=sorted(NEGATIVE)+sorted(POSITIVE)
anchor=pd.read_csv('ST2_Development_DINO_Adapte_0.69265.zip').rename(columns={'p_positive':'anchor'})
oof=pd.read_csv('st2_dino_rank8_anchor_oof.csv.gz')
raw=pd.read_csv('repo/annotations/artelingo28_train_val.csv',usecols=['split','painting','language','emotion'])
raw=raw.loc[raw.split.eq('train') & raw.painting.isin(m.tr.painting) & raw.emotion.isin(emotions)]
official=m.tr.set_index(['painting','language']).sort_index()
counts=pd.crosstab([raw.painting,raw.language],raw.emotion).reindex(index=official.index,columns=emotions,fill_value=0)
assert counts.sum(1).equals(official.n)
assert counts[sorted(POSITIVE)].sum(1).equals(official.k)
assert not set(raw.painting)&set(m.phase.painting)

class EmotionNet(nn.Module):
    def __init__(self,p,d):
        super().__init__()
        l=len(p)
        self.binary=m.Model(l,d,p)
        self.detail=nn.Linear(104,8*l)
        self.l=l
    def forward(self,x,a,mask):
        model=self.binary
        ct=mask.sum(1,keepdim=True).clamp_min(1)
        center=a.sum(1,keepdim=True)/ct
        spread=(a.square().sum(1,keepdim=True)/ct-center.square()).clamp_min(1e-6).sqrt()
        v=torch.cat([4*a,mask,4*center,4*spread,ct/8],dim=1)
        obs=model.obs[:3](v)
        im=model.im[:5](x)
        aux=self.detail(torch.cat([obs,im],1)).reshape(-1,self.l,2,4)
        q=model.im[5](im)
        logits=model.prior+model.bias+center*model.slope+.5*model.obs[3](obs)+.35*q[:,:-1]+.25*q[:,-1:]
        return logits,aux

def pred(fit,s0,s1,v,p):
    assert not set(s1.targets.painting)&set(fit.painting)
    i,a,ms,keys,(k,n)=m.prepare_masks(s0,p,True)
    j,b,o,idx,_=m.prepare_masks(s1,p)
    cc=np.zeros((len(keys),len(m.lang),8),np.float32)
    u=s0.targets
    assert set(u.painting)<=set(fit.painting)
    ri=keys.get_indexer(pd.MultiIndex.from_frame(u[SCENARIO])); ci=u.target_language.map(m.li).to_numpy()
    cc[ri,ci]=counts.reindex(pd.MultiIndex.from_arrays([u.painting,u.target_language])).to_numpy()
    assert np.array_equal(cc.sum(-1),n.numpy()) and np.array_equal(cc[:,:,4:].sum(-1),k.numpy())
    cc=m.t(cc.reshape(*cc.shape[:2],2,4))
    mat=np.column_stack([v[l] for l in ('clip','siglip','dino')])
    x,y=m.t(mat[i]),m.t(mat[j])
    rr=s1.targets[TARGET].copy()
    ri=idx.get_indexer(pd.MultiIndex.from_frame(rr[SCENARIO])); ci=rr.target_language.map(m.li).to_numpy()
    for aux in (0.,.45):
        out={10:[],24:[]}
        for seed in (42,108,407):
            torch.manual_seed(seed)
            g=torch.Generator().manual_seed(seed)
            net=EmotionNet(p,x.shape[1])
            opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
            for e in range(1,25):
                net.train()
                for z in torch.randperm(len(x),generator=g).split(256):
                    lg,dl=net(x[z],a[z],ms[z]); loss=(F.softplus(lg)*n[z]-lg*k[z]).sum()
                    if aux: loss=loss-aux*(F.log_softmax(dl,dim=-1)*cc[z]).sum()
                    loss=loss/n[z].sum()
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if e in out:
                    net.eval()
                    with torch.inference_mode():
                        out[e].append(torch.sigmoid(net(y,b,o)[0]).numpy()[ri,ci])
        for e,l in out.items(): rr[f'{"emo" if aux else "control"}-{e}']=np.mean(l,axis=0)
    return rr

def build(fit,s0,s1,f=None,dev=False):
    p=priors(fit)[0].reindex(m.lang).to_numpy()
    r=pred(fit,s0,s1,m.prepare(fit),p)
    s=s1.triples if len(s1.triples) else s1.sources.merge(s1.targets,on=SCENARIO,validate='many_to_many')
    o=s.merge(r,on=TARGET,validate='many_to_one')
    if dev:
        g=m.groups.query("split=='val'").rename(columns={'language':'target_language'})
        o=o.merge(g[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one')
        o=o.merge(anchor,on=KEYS['st2'],validate='one_to_one')
        assert len(o)==2320 and o.painting.nunique()==83
    else:
        a=oof.loc[oof.fold.eq(f)].drop(columns='fold').rename(columns={'gate_anchor':'anchor'})
        o=o.merge(a,on=KEYS['st2']+['mask'],validate='one_to_one')
    assert len(o)==len(s)
    return o

def arms(o):
    a=m.lg(o.anchor)
    d={'anchor':o.anchor}
    for e in (10,24):
        b=m.lg(o[f'emo-{e}']); c=m.lg(o[f'control-{e}'])
        for w in (.2,.4):
            d[f'blend|{e}|{w}']=expit((1-w)*a+w*b)
            d[f'offset|{e}|{w}']=expit(a+w*(b-c))
    return d

if __name__=='__main__':
    ss=m.simulate(m.tr,12,42); hh=m.simulate(m.tr,4,815);cv=[];fold_predictions=[]
    for f,b in m.folds.groupby('fold'):
        h=set(b.painting); fit=m.tr.loc[~m.tr.painting.isin(h)]
        print('starting fold',f,flush=True)
        o=build(fit,m.subset(ss,set(fit.painting)),m.subset(hh,h),f=f)
        cv.append({k:m.loss(o,v) for k,v in arms(o).items()})
        fold_predictions.append(o[KEYS['st2']+['mask']].assign(fold=f,**arms(o)))
        assert abs(cv[-1]['anchor']-[.6081683189677297,.7000500353221498,.6336490770995477][int(f)])<1e-8
        print(f,sorted(cv[-1].items(),key=lambda u:u[1])[:5],flush=True)
    avg=pd.DataFrame(cv).mean()
    ks=['anchor']+[min((k for k in avg.index if k.startswith(a)),key=lambda k:avg[k]) for a in ('blend','offset')]
    print('chosen on Train',[(k,avg[k]) for k in ks],flush=True)
    pd.concat(fold_predictions)[KEYS['st2']+['mask','fold']+ks].to_csv('st2_fine_emotion_oof.csv.gz',index=False)
    o=build(m.tr,ss,m.dev,dev=True); d=arms(o)
    assert abs(m.loss(o,o.anchor)-.6926519750332601)<1e-8
    result={'cv':[{k:f[k] for k in ks} for f in cv],'cv_mean':{k:float(avg[k]) for k in ks},
            'dev':{k:m.loss(o,d[k]) for k in ks},'dev_ci95':{k:paired(o,d[k],d['anchor']) for k in ks[1:]},
            'dev_control':{k:m.loss(o,o[k]) for k in o if k.startswith(('emo-','control-'))}}
    print(json.dumps(result,indent=2),flush=True)
    Path('st2_fine_emotion_result.json').write_text(json.dumps(result,indent=2))
    o[KEYS['st2']+['source_p_positive','k','n']].assign(**{k:d[k] for k in ks[1:]}).to_csv('st2_fine_emotion_scored.csv',index=False)
