"""Small CPU checks without training or evaluating the test split."""
import unittest
import torch
from methods import pool_size,retrieve,suppress
from guard import gated
from mirror import patch


class AdaptiveTests(unittest.TestCase):
    def test_pool_and_votes(self):
        sim = torch.tensor([[1.,.99,.8,.5],[1.,.99,.98,.97]])
        self.assertEqual(pool_size(sim,.035).tolist(),[3,4])
        lab = torch.tensor([[[0],[0],[1],[2]]]*2)
        v = retrieve(torch.zeros_like(lab),lab,sim,[.035,12,0])
        torch.testing.assert_close(v.sum(-1),torch.ones(2,1))
        self.assertEqual(v[0,0,2],0)
        self.assertAlmostEqual(float(v[1,0,2]),.25)

    def test_presence_and_protection(self):
        p = torch.tensor([[[.35,.65],[.9,.1],[.8,.2]]])
        low = torch.tensor([[.2,.1]])
        self.assertEqual(suppress(p,low,.65).argmax(-1).tolist(),[[0,0,0]])
        self.assertEqual(gated(p,low,.65,32,.65).tolist(),[[1,0,0]])
        self.assertEqual(gated(p,low,.65,0,1.).tolist(),[[1,0,0]])
        self.assertTrue(torch.equal(p,suppress(p,low,0)))

    def test_mirror_mask(self):
        x = torch.tensor([[[-1.,0,0],[-1.,1,0],[-1.,2,0],[1.,0,0],[1.,1,0],[1.,2,0]]])
        pairs = torch.tensor([[3,4,5,0,1,2]])
        alpha = torch.tensor([[.5,.5,.5,.5,.5,0.]])
        ids,w = patch(x,pairs,alpha)
        self.assertEqual(w[0,-1].sum(),0)
        self.assertTrue((ids[0,0][w[0,0]>0]>=3).all())
        self.assertTrue(torch.allclose(w[0,:5].float().sum(1),torch.ones(5),atol=.001))


if __name__=="__main__":
    unittest.main()
