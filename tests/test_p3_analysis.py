"""Independent hand-worked cases and end-to-end P3 exports (no weights/GPU)."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.analysis.analyze_results import export_analysis, part_size_diagnostics
from partseg.experiment_utils import ExperimentRun, save_evaluation
from partseg.partseg_engine import SegmentationMetrics, evaluate
from test_experiment_records import TinyDataset, RandomModel, NLL
from types import SimpleNamespace


def scores_for(predictions):
    values = np.full((1, len(predictions), 50), -10.)
    for index, part in enumerate(predictions):
        values[0, index, part] = 10
    return values


class P3Tests(unittest.TestCase):
    def test_part_size_diagnostics_excludes_absent_gt(self):
        rows=[{'gt_points':15,'pred_points':0,'intersection':0,'iou':0},
              {'gt_points':0,'pred_points':20,'intersection':0,'iou':0},
              {'gt_points':32,'pred_points':32,'intersection':32,'iou':1},
              {'gt_points':33,'pred_points':33,'intersection':33,'iou':1}]
        sizes=part_size_diagnostics(rows)
        self.assertEqual(sizes[0]['part_instances'],2)
        self.assertEqual(sizes[0]['completely_missed'],1)
        self.assertAlmostEqual(sizes[0]['point_recall'],32/47)
        self.assertEqual(sizes[1]['part_instances'],1)

    def test_hand_calculation_and_absent_parts(self):
        dataset = TinyDataset()
        dataset.seg_classes = {'Airplane': [0, 1, 2], 'Chair': [12, 13]}
        metrics = SegmentationMetrics(dataset)
        # IoUs: 2/3, 1/2, 1 (both absent) => 13/18.
        metrics.update(scores_for([0, 0, 0, 1]), np.array([[0, 0, 1, 1]]), [0], ['a'])
        self.assertAlmostEqual(metrics.shapes[0]['iou'], 13/18)
        self.assertEqual(metrics.part_rows[2]['union'], 0)
        self.assertEqual(metrics.part_rows[2]['iou'], 1)
        # GT-absent part 2 is predicted: its IoU must be zero.
        metrics.update(scores_for([0, 0, 2, 1]), np.array([[0, 0, 1, 1]]), [0], ['b'])
        self.assertEqual(metrics.part_rows[5]['iou'], 0)

    def test_class_and_instance_have_different_weights(self):
        metrics = SegmentationMetrics(TinyDataset())
        for identity in ['a', 'b']:
            metrics.update(scores_for([0, 1]), np.array([[0, 1]]), [0], [identity])
        metrics.update(scores_for([13, 12]), np.array([[12, 13]]), [4], ['c'])
        summary, _ = metrics.summary()
        self.assertAlmostEqual(summary['instance_miou'], 2/3)
        self.assertAlmostEqual(summary['class_miou'], 1/2)

    def test_full_analysis_exports_and_aggregation_guard(self):
        loader = DataLoader(TinyDataset(), batch_size=2)
        summary, categories, shapes, samples = evaluate(RandomModel(), NLL(), loader,
                torch.device('cpu'), 42, vis_samples=2, analysis=True)
        roles = [sample['selection'] for sample in samples if 'selection' in sample]
        self.assertEqual(roles, ['worst', 'median', 'worst', 'median'])
        matrix = np.asarray(summary['analysis']['confusion'])
        self.assertEqual(matrix.sum(), 8)
        self.assertAlmostEqual(np.trace(matrix)/8, summary['accuracy'])
        with tempfile.TemporaryDirectory() as folder:
            with ExperimentRun(folder, 'test', SimpleNamespace()) as run:
                save_evaluation(run, summary, categories, shapes, samples)
            out = run.directory / 'analysis'
            self.assertTrue(json.loads((out/'aggregation_check.json').read_text())['passed'])
            with (out/'per_shape_parts.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)
            self.assertEqual(len(list((run.directory/'predictions').glob('*.npz'))), 6)
            np.testing.assert_array_equal(np.load(out/'confusion_counts.npy'), matrix)
            bad = {**summary, 'instance_miou': -1}
            with self.assertRaisesRegex(ValueError, 'aggregation differs'):
                export_analysis(run.directory, bad, categories, shapes)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                export_analysis(run.directory, summary, categories, shapes + [shapes[0]])

    def test_no_visualization_still_exports_statistics(self):
        summary, _, _, samples = evaluate(RandomModel(), NLL(), DataLoader(TinyDataset()),
                                         torch.device('cpu'), 42, analysis=True)
        self.assertEqual(samples, [])
        self.assertEqual(np.asarray(summary['analysis']['confusion']).sum(), 8)


if __name__ == '__main__':
    unittest.main()
