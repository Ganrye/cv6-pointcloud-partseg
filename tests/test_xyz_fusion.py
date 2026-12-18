"""Small, independent checks for the production fusion path."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from partseg.fusion_training import calibration_indices, fit_gate
from train_partseg import parse_args

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from pointnet_part_seg_fusion import close_labels, get_model
from xyz_fusion import gates, geometry, structure


class FusionTests(unittest.TestCase):
    def test_gate_fit_protocol(self):
        args = parse_args(["--model", "pointnet_part_seg_fusion", "--log_dir", "new"])
        self.assertEqual((args.epoch, args.batch_size), (16, 32))
        labels = ["Bag"] * 7 + ["Chair"] * 6
        selected = calibration_indices(labels)
        self.assertEqual(selected, calibration_indices(labels))
        self.assertEqual(sum(labels[i] == "Chair" for i in selected), 3)
        self.assertEqual(len(set(selected)), 6)
        gate = gates.network()
        original = gate[0].weight.detach().clone()
        inputs = (torch.randn(4, 8, 78), torch.rand(4, 8, 4), torch.ones(4, 8, 4, dtype=torch.bool))
        rows = fit_gate(gate, inputs, 1, 2, 0.003, 42, lambda *args: None)
        self.assertGreater(rows[0]["loss"], 0)
        self.assertFalse(torch.equal(original, gate[0].weight))

    def test_duplicate_sources_and_geometry(self):
        source = torch.arange(300).repeat(2)[None]
        xyz = torch.randn(1, 300, 3).repeat(1, 2, 1)
        index, features, inverse = geometry.propose(xyz, source)
        self.assertEqual(features.shape, (1, 32, 8, 64))
        self.assertEqual(index.unique().numel(), 256)
        self.assertTrue(torch.equal(inverse[:, :300], inverse[:, 300:]))
        self.assertTrue(torch.equal(structure.unique_indices(source)[0][0, :300], torch.arange(300)))

    def test_absent_candidate_reverts_to_original(self):
        base = torch.tensor([[[0.8, 0.2, 0], [0.1, 0.9, 0]]])
        revised = torch.tensor([[[0.2, 0.3, 0.5], [0.8, 0.2, 0]]])
        final = close_labels(base, revised)
        torch.testing.assert_close(final[0, 0], base[0, 0])
        torch.testing.assert_close(final[0, 1], revised[0, 1])

    def test_invalid_experts_have_zero_weight(self):
        valid = torch.tensor([[[True, False, False, True]]])
        probs = torch.tensor([[[[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.5, 0.5]]]])
        result, weights = gates.mix(torch.zeros(1, 1, 78), probs, valid, [gates.network()])
        self.assertEqual(weights[~valid].sum().item(), 0)
        self.assertAlmostEqual(result.sum().item(), 1.0, places=6)

    def test_offline_forward_without_test_labels(self):
        parts = [[0, 1, 2, 3], [4, 5]] + [[6, 7]] * 14
        model = get_model(50, parts=parts, encoder={}).eval()
        model.frozen.mask[1, 4:6] = True
        model.scale_1.fill_(1)
        model.scale_3.fill_(1)
        for m in model.patches:
            m.sd.fill_(1)
        x = torch.randn(1, 3, 2048)
        c = F.one_hot(torch.tensor([1]), 16).float()
        source = torch.arange(2048)[None]
        votes = torch.zeros(1, 2048, 6)
        votes[:, :, :2] = 0.5
        with (
            torch.no_grad(),
            patch.object(model, "bank", return_value=(votes, votes)),
            patch.object(model.visual, "forward", return_value=(votes, torch.ones(1, 2048, 1))),
        ):
            logits, _ = model(x, c, source)
        self.assertEqual(logits.shape, (1, 2048, 50))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.all((logits.argmax(-1) >= 4) & (logits.argmax(-1) <= 5)))
        torch.testing.assert_close(logits.exp().sum(-1), torch.ones(1, 2048))
        with self.assertRaises(ValueError):
            model(x[:, :, :128], c, source)


if __name__ == "__main__":
    unittest.main()
