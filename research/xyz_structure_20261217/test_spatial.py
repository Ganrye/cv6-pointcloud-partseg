"""CPU invariants for the local graph, repeated samples and probability update."""
import unittest
import torch
from regions import unique_indices,connected,extract
from spatial import adjust,correction_terms


class Checks(unittest.TestCase):
    def test_graph(self):
        edges = torch.eye(8,dtype=torch.bool)
        for i in range(5):
            edges[i,i+1]=edges[i+1,i]=True
        edges[-1,-1]=False
        reach = connected(edges)
        self.assertEqual(reach[0].sum(),6)
        self.assertEqual(reach[-2].sum(),1)
        self.assertEqual(reach[-1].sum(),0)

    def test_copies(self):
        ids = torch.tensor([[4,9,3,4,3,9,5]])
        rep,rev = unique_indices(ids)
        torch.testing.assert_close(rep.gather(1,rev),torch.tensor([[0,1,2,0,2,1,6]]))
        p = torch.tensor([[[.4,.6,0.]]*7])
        i = torch.tensor([0])
        terms = correction_terms(p,torch.tensor([[.9,.2,0.]]),torch.tensor([[.4]]),
                                 torch.tensor([[.9]]),torch.tensor([.8]),i,i,
                                 rev[:,:1],rev)
        out = adjust(p,terms,.5,0,0)
        self.assertTrue(torch.equal(out[:,0],out[:,3]))
        self.assertTrue(out[0,0,0]>p[0,0,0])
        torch.testing.assert_close(out[:,1],p[:,1])
        self.assertTrue((out[...,2]==0).all())
        torch.testing.assert_close(out.sum(-1),torch.ones(1,7))

    def test_geometry_on_line(self):
        x = torch.zeros(1,64,3)
        x[0,:,0] = torch.linspace(-.5,.5,64)
        p = torch.zeros(1,64,6)
        p[...,0] = .8
        p[...,1] = .2
        result = extract(x,p,torch.arange(64)[None])
        self.assertGreater(result["obj"][0,0,14],.99)
        self.assertEqual(result["obj"][0,0,10],1.)
        self.assertTrue(torch.isfinite(result["point"]).all())


if __name__=="__main__":
    unittest.main()
