"""Contracts specific to the two six-channel experiments, with no trained files required."""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from train_partseg import parse_args
from partseg.acceptance_training import single_point_gain, split_objects
from tools.evaluate_normal_ablation import local_predictions, paired_intervals

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from pointnet_part_seg_b import FrozenB, get_model as Local
from pointnet_part_seg_normal_fusion import get_model, random_references, validate_bank
from xyz_fusion import gates
from xyz_fusion.retrieval import ReferenceBank, backbone_digest


class NormalTests(unittest.TestCase):
    @torch.no_grad()
    def test_paired_local_evaluation_reuses_one_proposal_and_matches_standard_inference(self):
        net = Local(50, normal_channel=True).eval()
        net.frozen.mask[0, :4] = True
        x = torch.randn(1, 512, 6)
        category = torch.eye(16)[:1]
        with patch.object(net.frozen, "forward", wraps=net.frozen.forward) as forward:
            predictions = local_predictions(net, x, category)
            forward.assert_called_once()
        for name, policy in [("normal", "baseline"), ("legacy", "legacy"), ("mlp", "learned")]:
            net.policy = policy
            scores, _ = net(x.transpose(1, 2), category)
            self.assertTrue(torch.equal(predictions[name], scores.argmax(-1)))

    def test_one_point_gain_handles_missing_parts_and_both_wrong(self):
        truth = np.array([0, 0, 1, 0, 1])
        first = np.array([0, 2, 0, 0, 1])
        changed = np.array([2, 0, 2, 1, 2])

        def score(pred):
            s = 0
            for part in range(3):
                union = (truth == part) | (pred == part)
                hit = (truth == part) & (pred == part)
                s += hit.sum() / union.sum() if union.any() else 1
            return s / 3

        actual = single_point_gain(truth, first, np.arange(5), changed, 3)
        for i, new_label in enumerate(changed):
            after = first.copy()
            after[i] = new_label
            self.assertAlmostEqual(actual[i], len(first) * (score(after) - score(first)))

    def test_local_refit_uses_a_reproducible_object_holdout(self):
        args = parse_args(["--model", "pointnet_part_seg_b", "--normal", "--log_dir", "new"])
        self.assertEqual((args.b_base, args.epoch), ("normal_b", 18))
        data = SimpleNamespace(classes=["A", "B"], datapath=[("A", "")] * 21 + [("B", "")] * 6)
        holdout = split_objects(data)
        self.assertEqual(holdout, split_objects(data))
        self.assertEqual(len(holdout), 3)
        self.assertEqual(sum(i >= 21 for i in holdout), 1)

    def test_explicit_training_channels_and_safe_defaults(self):
        opts = ["--model", "pointnet_part_seg_normal_fusion", "--log_dir", "new"]
        args = parse_args(opts + ["--normal", "--fit_controls"])
        self.assertEqual(args.fusion_base, "normal_fusion")
        self.assertTrue(args.fit_controls)
        with redirect_stderr(io.StringIO()):
            for invalid in [opts, ["--model", "pointnet_part_seg_fusion", "--normal", "--log_dir", "new"]]:
                with self.assertRaises(SystemExit):
                    parse_args(invalid)

    @torch.no_grad()
    def test_normals_reach_backbone_but_cannot_change_xyz_distance(self):
        model = FrozenB(normal_channel=True).eval()
        model.mask[0, :4] = True
        x = torch.randn(1, 6, 512)
        scores = torch.randn(1, 512, 50)
        features = torch.randn(1, 128, 512)
        with patch.object(model.net, "forward_with_features", return_value=(scores, None, features)) as call:
            a = model(x, torch.eye(16)[:1])
            y = x.clone()
            y[:, 3:] *= -10
            b = model(y, torch.eye(16)[:1])
        torch.testing.assert_close(call.call_args.args[0], y)
        self.assertEqual(a[5].shape, (1, 409, 32))
        self.assertEqual(a[7].shape[-1], 3)
        for i in range(5, 9):
            torch.testing.assert_close(a[i], b[i])

    @torch.no_grad()
    def test_normal_fusion_legal_labels_and_mirror_switch(self):
        parts = [[0, 1, 2, 3], [4, 5]] + [[6, 7]] * 14
        with self.assertRaises(ValueError):
            get_model(50, normal_channel=False, encoder={}, parts=parts)
        model = get_model(50, parts=parts, encoder={}, use_mirror=False).eval()
        self.assertEqual(model.frozen.net.conv1.in_channels, 6)
        self.assertFalse(any(hasattr(model, attr) for attr in ("arb", "patches", "regions")))
        model.frozen.mask[1, 4:6] = True
        v = torch.zeros(1, 2048, 6)
        v[:, :, :2] = 0.5
        bank = SimpleNamespace(five_votes=lambda *unused: v)
        with (
            patch.object(model, "bank", bank),
            patch.object(model.visual, "forward", return_value=(v, torch.zeros(1, 2048, 1))) as vision,
            patch("pointnet_part_seg_normal_fusion.correct", side_effect=lambda x, p: p) as reflect,
        ):
            x = torch.randn(1, 6, 2048)
            cat = torch.eye(16)[1:2]
            with self.assertRaises(ValueError):
                model(x[:, :3], cat)
            logits, _ = model(x, cat)
            self.assertFalse(reflect.called)
            model.use_mirror = True
            model(x, cat)
            reflect.assert_called_once()
            torch.testing.assert_close(vision.call_args.args[0], x[:, :3].transpose(1, 2))
        self.assertTrue(torch.isin(logits.argmax(-1), torch.tensor([4, 5])).all())
        torch.testing.assert_close(logits.exp().sum(-1), torch.ones(1, 2048))

    def test_no_cross_route_bank_and_no_checkpoint_aliasing(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "manifest.json").write_text(json.dumps({"normal_channel": False}))
            with self.assertRaises(ValueError):
                validate_bank(path, SimpleNamespace(), {"protocol": "normal_four", "normal_channel": True})
        one = {"frozen.net.w": torch.ones(4)}
        two = dict(one, **{"gates.0.weight": torch.zeros(4)})
        self.assertEqual(backbone_digest(one), backbone_digest(two))
        self.assertNotEqual(backbone_digest(one), backbone_digest({"frozen.net.w": torch.zeros(4)}))

    def test_random_control_preserves_object_category_and_count(self):
        cats = torch.arange(2).repeat_interleave(9)
        ds = SimpleNamespace(classes={"A": 0, "B": 1}, datapath=[("B", ""), ("A", ""), ("B", "")])
        a, b = [random_references(cats, ds, np.random.default_rng(42)) for _ in range(2)]
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(a.shape, (3, 5))
        for row, cat in zip(a, [1, 0, 1]):
            self.assertEqual(len(row.unique()), 5)
            self.assertTrue((cats[row] == cat).all())
        bank = ReferenceBank.__new__(ReferenceBank)
        torch.nn.Module.__init__(bank)
        bank.categories = cats
        with self.assertRaises(ValueError):
            bank.five_votes(torch.zeros(3, 8, 3), torch.zeros(3, 8, 128), torch.tensor([0, 1, 0]), a)

    def test_three_experts_and_feature_only_are_different_controls(self):
        self.assertEqual(gates.network(3)[0].in_features, 65)
        p = torch.tensor([[[[0.8, 0.2], [0.0, 0.0], [0.0, 0.0], [0.1, 0.9]]]])
        valid = torch.tensor([[[True, False, False, False]]])
        v, w = gates.mix(torch.zeros(1, 1, 78), p, valid, [gates.network()])
        torch.testing.assert_close(v, p[:, :, 0])
        torch.testing.assert_close(w[..., 3], torch.zeros(1, 1))

    def test_paired_intervals_resample_objects_not_points(self):
        groups = [np.array([0, 1]), np.array([2])]
        delta = np.array([0.01, 0.01, 0.04])
        bounds = paired_intervals(groups, delta, delta, np.array([1, 1, 2]), draws=20)
        np.testing.assert_allclose(bounds, [[2, 2], [2.5, 2.5], [1.5, 1.5]])
