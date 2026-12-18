import unittest
import numpy as np
import torch
from targets import outcomes
from train import make_weights
from select_tasks import utility, best_choice


class TestTasks(unittest.TestCase):
    def test_correct_position_required(self):
        y = torch.tensor([[0,0,1,1]])
        before = torch.zeros_like(y)
        r = torch.tensor([[0,1,2,32]])
        d = torch.tensor([[1,2,1,0]])
        labels = outcomes(before,d,r,y,torch.tensor([3]))[0]
        np.testing.assert_allclose(labels[0,2:],[0,0,0])
        np.testing.assert_allclose(labels[1,2:],[0,1,0])
        np.testing.assert_allclose(labels[2,2:],[1,0,1])
        np.testing.assert_allclose(labels[2,:2],[(2/3-.5+.5)/3,(2/3-.5+.5)/2],atol=1e-6)
        self.assertEqual(labels[3:].abs().sum(),0)

    def test_small_limit_and_absent_jump(self):
        y = torch.tensor([[0]*103+[1]*102])
        base = torch.zeros_like(y)
        d = base.clone()
        d[0,-1] = 1
        r = torch.zeros_like(y)
        lab = outcomes(base,d,r,y,torch.tensor([3]))[0,0]
        self.assertAlmostEqual(lab[1].item(),1/102)
        self.assertEqual(lab[2],1)
        fp = base.clone()
        fp[0,-1] = 2
        # Moving a wrong point off part 0 also shrinks its union by one.
        expected = (103/204-103/205-1)/3
        self.assertAlmostEqual(outcomes(base,fp,r,y,torch.tensor([3]))[0,0,0].item(),expected)

    def test_no_small(self):
        y = torch.tensor([[0]*103+[1]*103])
        lab = outcomes(y,1-y,torch.zeros_like(y),y,torch.tensor([2]))[0,0]
        np.testing.assert_allclose(lab,[-1,0,0,0,0])

    def test_rare_weights(self):
        y = torch.tensor([[1.,1.,1.,0.,0.],[1.,0.,0.,0.,0.],[-1.,0.,0.,1.,0.]])
        w = make_weights(y,torch.tensor([True,False,True]),True)
        self.assertTrue((w[0,:3]>w[1,:3]).all())
        self.assertEqual(w[1,3],0.)
        self.assertAlmostEqual(float(w[0,2]/w[2,2]),6.,places=5)

    def test_identity_and_competing_actions(self):
        out = np.zeros((3,3,5))
        out[:,0,2] = 1
        out[:,1,3] = 1
        index = np.array([[0,1,2],[0,1,1],[0,0,3]])
        score = utility(out,np.ones(3)*2,np.zeros(3),.1,.2,.5,.25)
        choice = best_choice(index,score,1,5,0)
        self.assertEqual(choice[0,1],2)
        self.assertEqual(choice[0,0],0)


if __name__=="__main__":
    unittest.main()
