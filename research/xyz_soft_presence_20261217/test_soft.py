"""CPU invariants for both continuous scoring rules."""
import unittest
import torch
from soft import adjust,frequency_adjust


class SoftTests(unittest.TestCase):
    def setUp(self):
        self.p = torch.tensor([[[.8,.2,0.],[.35,.65,0.],[.01,.99,0.]]])
        self.e = torch.tensor([[.95,.01,0.]])

    def test_probabilities_and_padding(self):
        for z in [adjust(self.p,self.e,4,2,.5,2),
                  frequency_adjust(self.p,self.e,self.e,8,1.,2,4)]:
            torch.testing.assert_close(z.sum(-1),torch.ones_like(z[...,0]))
            self.assertTrue((z[self.p>0]>0).all())
            self.assertTrue((z[self.p==0]==0).all())

    def test_identity(self):
        torch.testing.assert_close(adjust(self.p,self.e,0),self.p)
        torch.testing.assert_close(adjust(self.p,torch.ones_like(self.e),1.,2),self.p)

    def test_continuity_and_protection(self):
        weak = torch.tensor([[1.,.64999,0.]])
        strong = torch.tensor([[1.,.65001,0.]])
        a,b = [adjust(self.p,e,1.,2,0.,2) for e in (weak,strong)]
        self.assertTrue((b[...,1]>=a[...,1]).all())
        self.assertLess((a-b).abs().max().item(),1e-4)
        self.assertEqual(adjust(self.p,self.e,1.,2,0.,2)[0,2].argmax().item(),1)


if __name__=="__main__":
    unittest.main()
