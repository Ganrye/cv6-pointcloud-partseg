"""Evaluate a checkpoint and export complete metrics and visual reports."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import torch
from data_utils.ShapeNetDataLoader import PartNormalDataset
from experiment_utils import ExperimentRun, file_sha256, save_evaluation
from partseg_engine import evaluate

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'models'))


def parse_args(argv=None):
    parser = argparse.ArgumentParser('Evaluate ShapeNetPart and export prediction reports')
    parser.add_argument('--batch_size', type=int, default=24)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--num_point', type=int, default=2048)
    parser.add_argument('--log_dir', required=True)
    parser.add_argument('--normal', action='store_true')
    parser.add_argument('--num_votes', type=int, default=3)
    parser.add_argument('--eval_seed', type=int, default=None, help='explicit value > checkpoint seed > 42')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers; 0 disables multiprocessing')
    parser.add_argument('--vis_samples', type=int, default=16, help='number of preselected real objects to visualize; 0 disables pointcloud exports')
    parser.add_argument('--save_all_predictions', action='store_true',
                        help='save every sampled cloud/GT/prediction for paired P3 analysis; independent of --vis_samples')
    return parser.parse_args(argv)


def main(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    experiment = ROOT / 'log' / 'part_seg' / args.log_dir
    with ExperimentRun(experiment, 'test', args) as run:
        log = run.logger.info
        if not torch.cuda.is_available():
            raise RuntimeError('Testing requires CUDA')
        if args.num_votes < 1 or args.batch_size < 1 or args.num_workers < 0 or args.vis_samples < 0:
            raise ValueError('Use num_votes/batch_size >= 1 and num_workers/vis_samples >= 0')
        path = experiment / 'checkpoints/best_model.pth'
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if args.eval_seed is None:
            args.eval_seed = checkpoint.get('eval_sampling', {}).get('seed', 42)
        legacy = checkpoint.get('selection_split') != 'val'
        if legacy:
            log('LEGACY CHECKPOINT: old trainval/test protocol; results are not an independent test estimate')
        model_name = checkpoint.get('model')
        if not model_name:
            candidates = sorted((experiment / 'logs').glob('*.txt'))
            if len(candidates) != 1:
                raise ValueError('Legacy checkpoint requires exactly one model log in logs/')
            model_name = candidates[0].stem
        if 'normal_channel' in checkpoint and checkpoint['normal_channel'] != args.normal:
            raise ValueError('--normal must match the training checkpoint')
        root = ROOT / 'data/shapenetcore_partanno_segmentation_benchmark_v0_normal'
        dataset = PartNormalDataset(root=root, split='test', npoints=args.num_point, normal_channel=args.normal, eval_seed=args.eval_seed)
        if not legacy and checkpoint.get('split_fingerprints') != dataset.split_summary['membership_sha256']:
            raise ValueError('Dataset split fingerprints differ from the training checkpoint')
        run.update(args=vars(args).copy(), model=model_name, checkpoint={'path': str(path), 'sha256': file_sha256(path),
                   'epoch_zero_based': checkpoint.get('epoch'), 'selection_split': checkpoint.get('selection_split'),
                   'logging_run_id': checkpoint.get('logging_run_id')},
                   legacy_checkpoint=legacy, data=dataset.split_summary, eval_sampling=dataset.eval_sampling,
                   visual_selection='preselected file-order round robin, plus post-evaluation worst/lower-median shape IoU per category when vis_samples > 0')
        log('PARAMETER %s', json.dumps(vars(args)))
        log('TEST_SAMPLING %s', json.dumps(dataset.eval_sampling))
        module = importlib.import_module(model_name)
        device = torch.device('cuda:0')
        model = module.get_model(50, normal_channel=args.normal).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        criterion = module.get_loss().to(device)
        loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        summary, categories, shapes, samples = evaluate(
            model, criterion, loader, device, args.eval_seed, args.num_votes, args.vis_samples, analysis=True,
            prediction_dir=run.directory / 'all_predictions' if args.save_all_predictions else None)
        summary.update(independent_protocol=not legacy, checkpoint_sha256=run.config['checkpoint']['sha256'],
                       checkpoint_epoch=(checkpoint['epoch'] + 1) if 'epoch' in checkpoint else None,
                       eval_sampling=dataset.eval_sampling)
        save_evaluation(run, summary, categories, shapes, samples)
        log('Test loss %.6f | accuracy %.5f | class accuracy %.5f | Class mIoU %.5f | Instance mIoU %.5f | objects=%d points=%d seconds=%.2f',
            summary['loss'], summary['accuracy'], summary['class_accuracy'], summary['class_miou'],
            summary['instance_miou'], summary['objects'], summary['points'], summary['seconds'])
        for category, values in sorted(categories.items()):
            log('test category %s: IoU=%s objects=%d', category, values['iou'], values['count'])
        log('Report: %s', run.directory / 'report.html')


if __name__ == '__main__':
    main(parse_args())
