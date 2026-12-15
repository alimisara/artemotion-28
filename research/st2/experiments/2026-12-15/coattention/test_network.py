"""Synthetic smoke checks; does not require painting data or feature caches."""
import unittest
import numpy as np
import torch
from network import Model

class NetworkTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(92)
        self.model=Model(np.array([.69,.52,.81,.33]),11,True).eval()
        self.x=torch.randn(2,11)
        self.im=torch.randn(2,9,24)
        self.v=torch.rand(2,4)
        self.mask=torch.tensor([[1.,0.,1.,0.],[0.,0.,1.,1.]])
        self.conf=torch.randn(2,4)
    def test_masked_response_does_not_change_prediction(self):
        p0,_=self.model(self.x,self.im,self.v,self.mask,self.conf)
        q=self.v.clone(); q[self.mask==0]=1-q[self.mask==0]
        p1,_=self.model(self.x,self.im,q,self.mask,self.conf)
        torch.testing.assert_close(p0,p1,atol=1e-7,rtol=0)
    def test_patch_content_changes_coattention_not_pooled_control(self):
        p0,_=self.model(self.x,self.im,self.v,self.mask,self.conf)
        p1,_=self.model(self.x,torch.zeros_like(self.im),self.v,self.mask,self.conf)
        self.assertGreater((p0-p1).abs().max().item(),1e-5)
        control=Model(np.array([.69,.52,.81,.33]),11,False).eval()
        q0,_=control(self.x,self.im,self.v,self.mask,self.conf)
        q1,_=control(self.x,torch.zeros_like(self.im),self.v,self.mask,self.conf)
        torch.testing.assert_close(q0,q1,atol=0,rtol=0)
if __name__=='__main__':unittest.main()
