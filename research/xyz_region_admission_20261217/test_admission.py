import unittest
import torch
from admission import Local,regions
from consensus import restrict


class RegionTests(unittest.TestCase):
    def setUp(self):
        # Distinct indices 0..7 and 8..15, with duplicated samples of point 8.
        idx = torch.arange(16).view(1,2,8)
        inverse = torch.tensor([list(range(17))+[8,8,8,8]])
        self.region = regions(idx,inverse)
        self.base = torch.zeros(1,inverse.size(1),3)
        self.base[...,0] = 1.
        self.proposed = torch.ones_like(inverse)
        self.proposed[:,16] = 0
        self.votes = torch.zeros(1,2,8,3)
        self.votes[:,0,:4,1] = .8
        self.votes[:,1,0,1] = .99
        self.votes[...,0] = 1-self.votes[...,1]

    def rule(self):
        return Local(self.base,self.proposed,self.votes,self.region)

    def test_permission_cannot_cross_patch(self):
        r = self.rule()
        old = restrict(r.before,r.proposal,r.votes,4)
        self.assertEqual(old[0,8],1)
        self.assertEqual(r.decide()[0,:8].sum(),8)
        self.assertEqual(r.decide()[0,8:].sum(),0)
        self.assertEqual(r.support[0,1,1],1)
        self.assertEqual(r.decide()[0,16],0)

    def test_known_labels(self):
        self.base[0,0] = torch.tensor([0.,1.,0.])
        r = self.rule()
        self.assertTrue(torch.equal(r.decide(),self.proposed))
        self.assertEqual(r.decide(scope="all")[0,8],0)

    def test_local_peak(self):
        self.base[0,0] = torch.tensor([.65,.35,0.])
        r = self.rule()
        self.assertEqual(r.decide(6,1,.2,.05)[0,0],1)
        self.assertEqual(r.decide(6,1,.2,.05)[0,8],0)

    def test_vote_boundary(self):
        self.votes[0,0,3] = torch.tensor([.201,.799,0.])
        self.assertEqual(self.rule().decide().sum(),0)


if __name__=="__main__":
    unittest.main()
