import unittest
import numpy as np
import torch
from gain_data import gain,descriptors


def score(y,p,k):
    result = []
    for j in range(k):
        a,b = y==j,p==j
        result.append((a&b).sum()/(a|b).sum() if (a|b).any() else 1.)
    return np.mean(result)


class GainTests(unittest.TestCase):
    def test_all_patches(self):
        rng = np.random.default_rng(13)
        y,b,d = rng.integers(0,4,(3,5,2048))
        region = rng.integers(0,33,y.shape)
        d[region==32] = b[region==32]
        targets = gain(*[torch.tensor(a) for a in (b,d,region,y)],torch.full((len(y),),4))
        for i in range(len(y)):
            base = score(y[i],b[i],4)
            for j in range(32):
                changed = np.where(region[i]==j,d[i],b[i])
                self.assertAlmostEqual(targets[i,j].item(),score(y[i],changed,4)-base,places=7)

    def test_absent_jump_and_duplicates(self):
        y = torch.zeros((1,8),dtype=torch.long)
        d = torch.tensor([[1,1,1,0,0,0,0,0]])
        reg = torch.tensor([[3,3,3,4,5,6,7,32]])
        a = gain(y,d,reg,y,torch.tensor([2]))
        self.assertAlmostEqual(a[0,3].item(),(5/8)/2-1)
        self.assertEqual(a.count_nonzero(),1)
        self.assertTrue(torch.equal(a,-gain(d,y,reg,y,torch.tensor([2]))))

    def test_feature_invariance_outside(self):
        reg = torch.tensor([[0,0,1,1,32]])
        b = torch.tensor([[0,0,1,1,1]])
        d = torch.tensor([[2,0,0,1,1]])
        p = torch.nn.functional.one_hot(b,6).float()
        q = torch.nn.functional.one_hot(d,6).float()
        args = [b,d,reg,p,q,q.clone(),torch.randn(1,32,8,64),torch.ones(1,6),torch.tensor([3]),"joint","full"]
        x,s,i,j = descriptors(*args)
        q[:,4] = 0
        self.assertTrue(torch.equal(x,descriptors(*args)[0]))
        self.assertEqual(j.tolist(),[0,1])
        self.assertTrue((s>0).all())
        self.assertTrue((gain(b,d,reg,d,torch.tensor([3]))[i,j].abs()<=s+1e-6).all())
        args[1] = b
        empty = descriptors(*args)
        self.assertEqual(empty[0].shape,(0,x.size(1)))
        self.assertEqual(empty[1].numel(),0)


if __name__=="__main__":
    unittest.main()
