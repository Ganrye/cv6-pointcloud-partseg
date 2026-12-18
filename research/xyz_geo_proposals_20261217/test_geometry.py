import unittest
import torch
from geometry import propose
from study_geo import field,evidence,fuse
from consensus import restrict


class GeometryTests(unittest.TestCase):
    def test_unique_and_reproducible(self):
        torch.manual_seed(7)
        src = torch.arange(700)[None]%350
        xyz = torch.randn(1,350,3).repeat(1,2,1)
        packed,inverse,items = propose(xyz,src)
        _,_,repeat = propose(xyz,src,("geometry",))
        self.assertTrue(torch.equal(items["geometry"][0],repeat["geometry"][0]))
        self.assertTrue(torch.equal(inverse[:,:350],inverse[:,350:]))
        for idx,feat in items.values():
            self.assertEqual(feat.shape,(1,32,8,64))
            self.assertEqual(src.gather(1,packed.gather(1,idx.flatten(1))).unique().numel(),256)

    def test_zero_prior_and_shared_copies(self):
        idx = torch.arange(8).reshape(1,1,8)
        inverse = torch.tensor([[0,0,1,2,3,4,5,6,7,8,9]])
        q = torch.zeros(1,1,8,6)
        q[...,2] = 1
        f = field(idx,q,inverse)
        p = torch.zeros(1,11,6)
        p[...,0] = 1
        result = fuse(p,evidence(p,f),.65,1.5)
        self.assertTrue(torch.equal(result[:,9:],p[:,9:]))
        self.assertTrue((result[:,:9].argmax(-1)==2).all())
        self.assertTrue(torch.allclose(result.sum(-1),torch.ones_like(p[...,0])))

    def test_distinct_support(self):
        before = torch.zeros(1,50,dtype=torch.long)
        proposed = before+1
        votes = torch.zeros(1,2,8,6)
        votes[:,:,:3,1] = .9
        self.assertTrue(torch.equal(restrict(before,proposed,votes,4),before))
        votes[:,0,3,1] = .8
        self.assertTrue(torch.equal(restrict(before,proposed,votes,4),proposed))
        self.assertTrue(torch.equal(restrict(before,proposed,votes,9),before))


if __name__=="__main__":
    unittest.main()
