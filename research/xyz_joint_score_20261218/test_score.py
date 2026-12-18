import unittest
import numpy as np
from score import fit,calibrate,crossfit,joint_score,best_choice,folds


class ScoringTests(unittest.TestCase):
    def test_monotone_and_finite(self):
        p = np.array([0.,.01,.5,.9,1.])
        index = np.tile([0,0,1],(len(p),1))
        for y in (np.zeros(5),np.ones(5),np.arange(5)%2):
            q = calibrate(p,index,[fit(p,y)])
            self.assertTrue(np.isfinite(q).all() and (np.diff(q)>=0).all())

    def test_object_holdout(self):
        f = folds(np.repeat([0,1],15))
        idx = np.array([[i,3,a] for i in range(30) for a in range(1,6)])
        r = np.random.default_rng(49)
        p,y = r.random(len(idx)),r.random(len(idx))>.5
        oof,_ = crossfit(p,idx,y,f)
        same = f[idx[:,0]]==1
        y[same] = ~y[same]
        altered,_ = crossfit(p,idx,y,f)
        np.testing.assert_array_equal(oof[same],altered[same])

    def test_risk_and_noop(self):
        score = joint_score(np.array([.2,.8,.9]),np.array([.1,.1,-.1]),.01,.5,.5,.5,.10)
        self.assertGreater(score[1],score[0])
        idx = np.array([[0,0,3],[0,0,2],[0,1,1]])
        self.assertEqual(best_choice(idx,score,1,5,0.)[0,:2].tolist(),[2,0])
        self.assertEqual(best_choice(idx,np.zeros(3),1,5,0.).sum(),0)

    def test_rank_specific(self):
        p = np.full(5,.5)
        idx = np.array([[0,0,a] for a in range(1,6)])
        prob = calibrate(p,idx,[[1,a] for a in range(5)])
        self.assertTrue((np.diff(prob)>0).all())


if __name__=="__main__":
    unittest.main()
