"""Paired-point changes and refusal to compare unaligned prediction arrays."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.analysis.compare_evaluations import compare, point_changes
from partseg.experiment_utils import ExperimentRun, save_evaluation
from partseg.partseg_engine import evaluate
from test_experiment_records import TinyDataset, RandomModel, NLL


class PairedTests(unittest.TestCase):
    def test_four_disjoint_point_transitions(self):
        result = point_changes(np.array([0,0,0,0]),np.array([1,0,0,1]),np.array([0,1,0,1]))
        self.assertEqual(result, {'wrong_to_right':1,'right_to_wrong':1,'both_right':1,'both_wrong':1})

    def test_prediction_export_and_alignment_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            dirs = []
            for seed in (42,43):
                with ExperimentRun(folder,'test',SimpleNamespace(num_votes=1)) as run:
                    summary,categories,shapes,samples=evaluate(RandomModel(),NLL(),DataLoader(TinyDataset(),batch_size=2),
                        torch.device('cpu'),seed,analysis=True,prediction_dir=run.directory/'all_predictions')
                    # Sampling is identical; model RNG differs for this synthetic comparison.
                    summary.update(eval_sampling={'seed':7,'npoints':4},checkpoint_sha256=str(seed))
                    save_evaluation(run,summary,categories,shapes,samples)
                    dirs.append(run.directory)
            out=Path(folder)/'comparison'
            result=compare(*dirs,out,make_figures=False)
            self.assertEqual(result['points'],8)
            self.assertTrue(result['exact_points_and_gt_alignment'])
            first=dirs[1]/'all_predictions/000000.npz'
            with np.load(first) as data:
                arrays={k:data[k].copy() for k in data.files}
            arrays['points']=arrays['points'][::-1]
            np.savez_compressed(first,**arrays)
            with self.assertRaisesRegex(ValueError,'not exactly aligned'):
                compare(*dirs,out,make_figures=False)


if __name__=='__main__':
    unittest.main()
