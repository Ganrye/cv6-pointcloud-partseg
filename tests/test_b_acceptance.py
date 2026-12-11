"""Regression tests for the frozen XYZ+B inference contract."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'models'))
from pointnet_part_seg import get_model as PointNet
from pointnet_part_seg_b import AcceptanceMLP, get_model as XYZB


class AcceptanceTests(unittest.TestCase):
    def test_pointnet_endpoint_matches_existing_classifier_input(self):
        with torch.no_grad():
            for normals in (False, True):
                net = PointNet(50, normal_channel=normals).eval()
                points = torch.randn(2, 6 if normals else 3, 32)
                category = torch.eye(16)[:2]
                captured = []
                hook = net.convs4.register_forward_pre_hook(lambda mod, args: captured.append(args[0]))
                usual_scores, usual_transform = net(points, category)
                scores, transform, features = net.forward_with_features(points, category)
                hook.remove()
                self.assertTrue(torch.equal(usual_scores, scores))
                self.assertTrue(torch.equal(usual_transform, transform))
                self.assertTrue(torch.equal(captured[0], features))

    def test_decision_uses_three_logits_and_ignores_auxiliary_output(self):
        gate = AcceptanceMLP()
        inputs = torch.zeros(2, 40)
        for good_logit, expected in ((0.3, False), (0.8, True)):
            for utility in (-100., 100.):
                logits = torch.tensor([[0., good_logit, 0., utility]]).expand(2, -1)
                with patch.object(gate.net, 'forward', return_value=logits):
                    self.assertEqual(gate(inputs).tolist(), [expected] * 2)

    def test_legacy_accepts_equal_confidence_and_keeps_unselected_points(self):
        model = XYZB(50, policy='legacy')
        candidates = torch.tensor([[0, 2]])
        p = torch.tensor([[[.75, .25], [.5, .5], [.25, .75]]])
        pc = p[:, [0, 2]]
        proposal = torch.tensor([[[.25, .75], [.60, .40]]])
        fields = (p, p.argmax(-1), candidates, pc, proposal, None, None, None, None)
        with patch.object(model.frozen, 'forward', return_value=fields):
            pred, _ = model(torch.zeros(1, 3, 3), torch.eye(16)[:1])
        expected = torch.stack((proposal[:, 0], p[:, 1], p[:, 2]), 1)
        torch.testing.assert_close(pred.exp(), expected)


if __name__ == '__main__':
    unittest.main()

