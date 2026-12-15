"""Source-vote/patch co-attention and the matched no-patch control."""
import math
import numpy as np
import torch
from scipy.special import logit
from torch import nn

def att(Q,K,V,ms=None):
    S=(Q@K.transpose(1,2)) / math.sqrt(Q.shape[-1])
    if ms is not None: S=S.masked_fill(~ms[:,None,:],-1e4)
    return S.softmax(-1)@V

class Model(nn.Module):
    def __init__(self,prior,dim,cross):
        super().__init__()
        d=24; self.cross=cross; L=len(prior)
        self.register_buffer('prior',torch.as_tensor(logit(np.clip(prior,.01,.99)),dtype=torch.float32))
        self.lang=nn.Parameter(torch.randn(L,d)*.17)
        self.global_visual=nn.Sequential(nn.Dropout(.26),nn.Linear(dim,d),nn.LayerNorm(d),nn.SiLU())
        self.patch=nn.Sequential(nn.Linear(d,d),nn.LayerNorm(d),nn.GELU(),nn.Dropout(.20))
        self.pos=nn.Parameter(torch.randn(9,d)*.04)
        self.src=nn.Sequential(nn.Linear(d+4,d),nn.LayerNorm(d),nn.SiLU())
        self.query=nn.Linear(d,d,bias=False)
        self.pic_key=nn.Linear(d,d,bias=False); self.pic_value=nn.Linear(d,d)
        self.src_key=nn.Linear(d,d,bias=False); self.src_value=nn.Linear(d,d)
        self.vote_patch=nn.Linear(d,d,bias=False)
        self.patch_vote=nn.Linear(d,d,bias=False)
        self.rq=nn.Linear(d,d,bias=False)
        self.img_out=nn.Linear(d,1)
        self.head=nn.Sequential(nn.Linear(3*d+3,d),nn.SiLU(),nn.Dropout(.22),nn.Linear(d,1))
        self.slope=nn.Parameter(torch.tensor(2.7))
    def forward(self,x,im,v,seen,c):
        L=self.lang.shape[0]
        gv=self.global_visual(x)
        mode=self.lang[None,:,:]+.35*gv[:,None,:]
        ip=self.prior+.28*self.img_out(mode).squeeze(-1)
        r=(v-ip.sigmoid())*seen
        n=seen.sum(1,keepdim=True).clamp_min(1)
        avg=r.sum(1,keepdim=True)/n
        sd=(r.square().sum(1,keepdim=True)/n-avg.square()).clamp_min(1e-6).sqrt()
        a=torch.cat([self.lang.expand(len(v),L,-1),torch.stack((v,4*r, (v-self.prior.sigmoid())*seen,c),-1)],-1)
        src=self.src(a); sq=self.query(mode)
        if self.cross:
            pv=self.patch(im)+self.pos
            # Patches collect a summary of the vote evidence before targets attend;
            # each reveal token independently collects context from the painting.
            sv1=src+.35*att(self.vote_patch(src),self.pic_key(pv),self.pic_value(pv))
            pv1=pv+.35*att(self.patch_vote(pv),self.src_key(src),self.src_value(src),seen.bool())
            h=att(sq,self.src_key(sv1),self.src_value(sv1),seen.bool())
            pix=att(self.rq(mode+h),self.pic_key(pv1),self.pic_value(pv1))
        else:
            h=att(sq,self.src_key(src),self.src_value(src),seen.bool())
            pix=gv[:,None,:].expand(-1,L,-1)
        mu=torch.cat([mode,h,pix,torch.cat([avg,sd,n/7.],1)[:,None,:].expand(-1,L,-1)],-1)
        return ip+self.slope*avg+.35*self.head(mu).squeeze(-1),ip
