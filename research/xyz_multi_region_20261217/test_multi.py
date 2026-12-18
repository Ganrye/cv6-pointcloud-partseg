import unittest
import torch
import numpy as np
from actions import alternatives
from evaluate_choices import best_choice,apply
from gain_data import gain


class MultiTests(unittest.TestCase):
    def test_weak_label_and_repeated_source(self):
        out = torch.zeros(1,32,8,6)
        out[...,0] = .9
        out[...,1] = .1
        out[0,0,0,:2] = torch.tensor([.65,.35])
        slots = torch.tensor([[0,0,1,2,3,256]])
        before = torch.zeros_like(slots)
        candidates = list(alternatives(out,slots,torch.tensor([2]),before,before))
        self.assertEqual(len(candidates),5)
        self.assertTrue(torch.equal(candidates[1],before))
        self.assertEqual(candidates[3].tolist(),[[1,1,0,0,0,0]])
        for d in candidates:
            self.assertEqual(int(d[0,-1]),0)
            self.assertTrue((d<2).all())

    def test_noop_tie_and_winner(self):
        idx = np.array([[0,1,1],[0,1,2],[0,2,3],[0,3,1],[0,3,4]])
        scores = np.array([.4,.6,-.3,.1,.1])
        choice = best_choice(idx,scores,1,5,.1)
        self.assertEqual(choice[0,:4].tolist(),[0,2,0,0])
        self.assertEqual(best_choice(idx,scores,1,1,.1)[0,1],1)
        options = np.arange(6).reshape(1,6,1).repeat(5,axis=2)
        self.assertEqual(apply(options,np.array([[1,1,2,3,32]]),choice).tolist(),[[2,2,0,0,0]])

    def test_actual_delta(self):
        before = torch.zeros((1,8),dtype=torch.long)
        proposal = before.clone()
        proposal[0,0:2] = 1
        region = torch.tensor([[0,0,1,2,3,4,5,6]])
        k = torch.tensor([2])
        self.assertAlmostEqual(float(gain(before,proposal,region,before,k)[0,0]),-.625)
        self.assertAlmostEqual(float(gain(before,proposal,region,proposal,k)[0,0]),.625)


if __name__=="__main__":
    unittest.main()
