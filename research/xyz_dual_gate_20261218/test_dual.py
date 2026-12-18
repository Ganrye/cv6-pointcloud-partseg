import unittest
import torch
import numpy as np
from dual import Dual,net_correct
from policy import Gate
from gain_data import gain


class GateTests(unittest.TestCase):
    def test_objectives_can_disagree(self):
        # One rare true part is recovered while two common points are lost.
        y = torch.tensor([[1,0,0,0,0,0,0,0,0,0]])
        before = torch.zeros_like(y)
        after = torch.tensor([[1,1,1,0,0,0,0,0,0,0]])
        reg = torch.zeros_like(y)
        self.assertEqual(net_correct(before,after,reg,y)[0,0],-1)
        self.assertGreater(gain(before,after,reg,y,torch.tensor([2]))[0,0],0)

    def test_gate_and_noop(self):
        g = Gate.__new__(Gate)
        g.region = np.array([[0,0,1,2,32]])
        g.options = np.arange(6).reshape(1,6,1).repeat(5,axis=2)
        g.index = np.array([[0,0,1],[0,0,4],[0,1,3],[0,2,2]])
        g.p = np.array([.2,.49,.5,.9])
        g.base = np.array([.1,1.,.2,-.3])
        g.cfg = {"cut":0.}
        result,_ = g.decide(0.,.5)
        self.assertEqual(result.tolist(),[[1,1,3,0,0]])
        self.assertEqual(g.decide(.5,.5)[0].tolist(),[[0,0,3,0,0]])

    def test_gradients(self):
        model = Dual()
        x = torch.randn(10,98)
        for output in model(x):
            gradients = torch.autograd.grad(output.sum(),model.shared[0].weight,retain_graph=True)
            self.assertGreater(gradients[0].abs().sum().item(),0)


if __name__=="__main__":
    unittest.main()
