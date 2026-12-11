import csv
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from partseg.experiment_utils import ExperimentRun, append_csv, write_json, save_evaluation
from partseg.partseg_engine import SegmentationMetrics, evaluate


class TinyDataset(Dataset):
    split = 'test'
    classes = {'Airplane': 0, 'Chair': 4}
    seg_classes = {'Airplane': [0, 1], 'Chair': [12, 13]}
    datapath = [('Airplane', '02691156/first.txt'), ('Chair', '03001627/second.txt')]

    @staticmethod
    def object_id(path):
        return str(Path(path).with_suffix('')).replace('\\', '/')

    def __len__(self):
        return 2

    def __getitem__(self, index):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], dtype=np.float32)
        return points, np.array([0 if index == 0 else 4]), np.array([0, 1, 0, 1] if index == 0 else [12, 13, 12, 13])


class RandomModel(torch.nn.Module):
    def forward(self, points, labels):
        return F.log_softmax(torch.rand(len(points), points.shape[-1], 50), dim=-1), None


class NLL(torch.nn.Module):
    def forward(self, scores, target, features):
        return F.nll_loss(scores, target)


class ExperimentRecordsTests(unittest.TestCase):
    def test_metrics_follow_object_category_and_handle_absent_parts(self):
        dataset = TinyDataset()
        metrics = SegmentationMetrics(dataset)
        scores = np.full((2, 4, 50), -10.)
        scores[0, :, 0] = 2
        scores[1, :, 12] = 2
        scores[:, :, 49] = 100  # Invalid part for both supplied object categories.
        truth = np.array([[0, 1, 0, 1], [12, 13, 12, 13]])
        predictions = metrics.update(scores, truth, [0, 4], ['plane', 'chair'])
        np.testing.assert_array_equal(predictions[0], [0, 0, 0, 0])
        summary, categories = metrics.summary()
        self.assertEqual(summary['accuracy'], 0.5)
        self.assertEqual(summary['instance_miou'], 0.25)
        self.assertEqual(categories['Chair']['count'], 1)
        self.assertEqual(len(metrics.shapes), 2)

    def test_evaluation_is_repeatable_and_restores_training_rng(self):
        loader = DataLoader(TinyDataset(), batch_size=1)
        torch.manual_seed(123)
        before = torch.get_rng_state().clone()
        first = evaluate(RandomModel(), NLL(), loader, torch.device('cpu'), 7, vis_samples=2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        second = evaluate(RandomModel(), NLL(), loader, torch.device('cpu'), 7, vis_samples=2)
        for key in ('loss', 'accuracy', 'class_accuracy', 'class_miou', 'instance_miou'):
            self.assertEqual(first[0][key], second[0][key])
        self.assertEqual([s['category'] for s in first[3]], ['Airplane', 'Chair'])
        for a, b in zip(first[3], second[3]):
            np.testing.assert_array_equal(a['prediction'], b['prediction'])

    def test_sessions_do_not_overwrite_configs_and_failures_are_recorded(self):
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(model='pointnet_part_seg')
            with ExperimentRun(folder, 'train', args) as first:
                original = first.directory
            with self.assertRaisesRegex(RuntimeError, 'probe failure'):
                with ExperimentRun(folder, 'train', args) as second:
                    raise RuntimeError('probe failure')
            self.assertNotEqual(original, second.directory)
            self.assertEqual(json.loads((original / 'config.json').read_text())['status'], 'completed')
            failed = json.loads((second.directory / 'config.json').read_text())
            self.assertEqual(failed['status'], 'failed')
            self.assertEqual(failed['error'], 'probe failure')

    def test_exports_contain_actual_predictions_and_valid_json(self):
        with tempfile.TemporaryDirectory() as folder:
            loader = DataLoader(TinyDataset(), batch_size=2)
            summary, categories, shapes, samples = evaluate(RandomModel(), NLL(), loader, torch.device('cpu'), 42, vis_samples=2)
            with ExperimentRun(folder, 'test', SimpleNamespace()) as run:
                save_evaluation(run, summary, categories, shapes, samples)
            self.assertTrue((run.directory / 'report.html').is_file())
            self.assertNotIn('__REPORT_DATA__', (run.directory / 'report.html').read_text(encoding='utf-8'))
            self.assertEqual(len(list((run.directory / 'figures').glob('*.png'))), 3)
            with (run.directory / 'per_shape.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)
            for sample in samples:
                with np.load(run.directory / 'predictions' / (sample['object_id'].replace('/', '_') + '.npz')) as archive:
                    np.testing.assert_array_equal(archive['prediction'], sample['prediction'])
            write_json(Path(folder) / 'nonfinite.json', {'missing': float('nan')})
            self.assertIsNone(json.loads((Path(folder) / 'nonfinite.json').read_text())['missing'])

    def test_csv_schema_mismatch_does_not_corrupt_existing_records(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'metrics.csv'
            append_csv(path, {'epoch': 1, 'loss': 2.0})
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                append_csv(path, {'other_field': 5})
            self.assertEqual(path.read_bytes(), before)

    def test_epoch_records_and_session_curves_are_written(self):
        with tempfile.TemporaryDirectory() as folder:
            with ExperimentRun(folder, 'train', SimpleNamespace(model='pointnet_part_seg')) as run:
                for epoch in (1, 2):
                    run.record_epoch({'epoch': epoch, 'learning_rate': 0.001,
                                      'train_loss': 2 / epoch, 'val_loss': 3 / epoch,
                                      'train_accuracy': 0.4, 'val_accuracy': 0.5,
                                      'val_class_miou': 0.3, 'val_instance_miou': 0.4},
                                     {'Airplane': {'count': 1, 'iou': 0.4}})
            with (Path(folder) / 'metrics.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['epoch'] for row in rows], ['1', '2'])
            self.assertTrue(all(row['run_id'] == run.run_id for row in rows))
            self.assertTrue((Path(folder) / 'figures/learning_curves.png').is_file())
            self.assertEqual(len((Path(folder) / 'metrics.jsonl').read_text().splitlines()), 2)


if __name__ == '__main__':
    unittest.main()
