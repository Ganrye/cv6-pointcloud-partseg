"""Evaluate a checkpoint and export complete metrics and visual reports."""
import argparse
from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
import sys

import torch
from data_utils.ShapeNetDataLoader import PartNormalDataset
from partseg.experiment_utils import ExperimentRun, file_sha256, save_evaluation
from partseg.partseg_engine import b_inference_precision, evaluate

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'models'))


def parse_args(argv=None):
    parser = argparse.ArgumentParser('Evaluate ShapeNetPart and export prediction reports')
    parser.add_argument('--batch_size', type=int, help='default 8 for fusion or normal+B, otherwise 24')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--num_point', type=int, default=2048)
    parser.add_argument('--log_dir', required=True)
    parser.add_argument('--normal', action='store_true')
    parser.add_argument('--num_votes', type=int, default=None, help='forward passes (PointNet+B or fusion: 1, otherwise 3)')
    parser.add_argument('--no_mirror', action='store_true', help='normal fusion only: skip the final reflection')
    parser.add_argument('--b_policy', choices=('learned', 'legacy', 'baseline'),
                        help='PointNet+B: learned acceptance (default), confidence rule or PointNet alone')
    parser.add_argument('--eval_seed', type=int, default=None, help='explicit value > checkpoint seed > 42')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers; 0 disables multiprocessing')
    parser.add_argument('--vis_samples', type=int, default=16, help='number of preselected real objects to visualize; 0 disables pointcloud exports')
    parser.add_argument('--save_all_predictions', action='store_true',
                        help='save every sampled cloud/GT/prediction for paired P3 analysis; independent of --vis_samples')
    return parser.parse_args(argv)


def main(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    experiment = ROOT / 'log' / 'part_seg' / args.log_dir
    with ExperimentRun(experiment, 'test', args) as run, ExitStack() as settings:
        log = run.logger.info
        if not torch.cuda.is_available():
            raise RuntimeError('Testing requires CUDA')
        if (args.num_votes is not None and args.num_votes < 1) or (args.batch_size is not None and args.batch_size < 1) or args.num_workers < 0 or args.vis_samples < 0:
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
        # Older local XYZ+B bundles have the same state_dict but name an experiment-local adapter.
        if model_name == 'log.part_seg.xyz_gate_pointnext_20261201.gate_native':
            model_name = 'pointnet_part_seg_b'
        # Historical six-channel packages kept their inference adapters under log/.
        normal_alias = {
            'log.part_seg.normals_local_gate_20261201.native_mlp': 'learned',
            'log.part_seg.normals_local_gate_20261201.native_legacy': 'legacy',
        }
        old_policy = normal_alias.get(model_name)
        if old_policy:
            model_name = 'pointnet_part_seg_b'
        use_b = model_name == 'pointnet_part_seg_b'
        normal_fusion = model_name == 'pointnet_part_seg_normal_fusion'
        fusion = normal_fusion or model_name == 'pointnet_part_seg_fusion'
        no_mirror = getattr(args, 'no_mirror', False)
        if no_mirror and not normal_fusion:
            raise ValueError('--no_mirror is only for normal fusion')
        if args.batch_size is None:
            args.batch_size = 8 if fusion or (use_b and args.normal) else 24
        b_policy = getattr(args, 'b_policy', None)
        if b_policy is not None and not use_b:
            raise ValueError('--b_policy requires a pointnet_part_seg_b checkpoint')
        if args.num_votes is None:
            args.num_votes = 1 if use_b or fusion else 3
        if use_b:
            args.b_policy = b_policy or old_policy or 'learned'
        if use_b or fusion:
            settings.enter_context(b_inference_precision())
        if normal_fusion or (use_b and args.normal):
            if not args.normal or (args.num_point, args.num_votes, args.eval_seed) != (2048, 1, 42):
                raise ValueError('Normal experiments require --normal, 2048 points, one vote and eval_seed 42')
        if use_b and args.normal and not checkpoint.get('normal_channel'):
            raise ValueError('Expected a six-channel PointNet+B checkpoint')
        if fusion:
            if args.num_point != 2048 or args.num_votes != 1 or args.normal != normal_fusion:
                raise ValueError('Fusion requires matching input channels, 2048 points and a single forward pass')
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError('The DINOv2 depth encoder requires CUDA BF16 support')
        if 'normal_channel' in checkpoint and checkpoint['normal_channel'] != args.normal:
            raise ValueError('--normal must match the training checkpoint')
        root = ROOT / 'data/shapenetcore_partanno_segmentation_benchmark_v0_normal'
        dataset = PartNormalDataset(root=root, split='test', npoints=args.num_point, normal_channel=args.normal,
                                    eval_seed=args.eval_seed, return_source=fusion and not normal_fusion)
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
        model_options = {'policy': args.b_policy} if use_b else {}
        if fusion:
            bank = experiment / 'bank'
            if not bank.exists() and 'bank_experiment' in checkpoint:
                bank = ROOT / 'log' / 'part_seg' / checkpoint['bank_experiment'] / 'bank'
            module.validate_bank(bank, dataset, checkpoint)
            run.update(fusion=dict(protocol=checkpoint['protocol'], train_bank=file_sha256(bank/'manifest.json'),
                                   gate_fit=checkpoint['gate_fit'], test_reused=checkpoint['test_reused']))
            model_options = dict(parts=checkpoint['parts'], encoder=checkpoint['encoder'], bank=bank)
            if normal_fusion:
                model_options.update(use_mirror=not no_mirror)
        model = module.get_model(50, normal_channel=args.normal, **model_options).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        criterion = module.get_loss().to(device)
        loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        summary, categories, shapes, samples = evaluate(
            model, criterion, loader, device, args.eval_seed, args.num_votes, args.vis_samples, analysis=True,
            prediction_dir=run.directory / 'all_predictions' if args.save_all_predictions else None)
        summary.update(independent_protocol=not legacy, checkpoint_sha256=run.config['checkpoint']['sha256'],
                       checkpoint_epoch=(checkpoint['epoch'] + 1) if 'epoch' in checkpoint else None,
                       eval_sampling=dataset.eval_sampling)
        if use_b:
            summary['b_policy'] = args.b_policy
            if args.normal:
                summary.update(test_reused=True, independent_protocol=False)
        if fusion:
            summary.update(fusion=run.config['fusion'], independent_protocol=False)
            if normal_fusion:
                summary.update(mirror=not no_mirror, test_reused=True)
        if use_b or fusion:
            rows = summary['analysis']['per_shape_parts']
            small = [row for row in rows if 0 < row['gt_points'] <= .05 * args.num_point]
            summary['small_part_instances'] = len(small)
            summary['small_part_miou'] = sum(r['iou'] for r in small) / len(small) if small else None
            summary['small_part_missed'] = sum(r['pred_points'] == 0 for r in small)
            summary['absent_part_false_positives'] = sum(r['gt_points'] == 0 and r['pred_points'] > 0 for r in rows)
        save_evaluation(run, summary, categories, shapes, samples)
        log('Test loss %.6f | accuracy %.5f | class accuracy %.5f | Class mIoU %.5f | Instance mIoU %.5f | objects=%d points=%d seconds=%.2f',
            summary['loss'], summary['accuracy'], summary['class_accuracy'], summary['class_miou'],
            summary['instance_miou'], summary['objects'], summary['points'], summary['seconds'])
        for category, values in sorted(categories.items()):
            log('test category %s: IoU=%s objects=%d', category, values['iou'], values['count'])
        log('Report: %s', run.directory / 'report.html')


if __name__ == '__main__':
    main(parse_args())
