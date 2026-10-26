"""Train on train, select checkpoints on val, and record each run independently."""
import argparse
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import torch
from data_utils.ShapeNetDataLoader import PartNormalDataset, SPLIT_POLICY
from experiment_utils import ExperimentRun, file_sha256
from partseg_engine import train_epoch, evaluate

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'models'))


def parse_args(argv=None):
    parser = argparse.ArgumentParser('Train ShapeNetPart with independent validation')
    parser.add_argument('--model', default='pointnet_part_seg')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epoch', type=int, default=251)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--optimizer', default='Adam')
    parser.add_argument('--log_dir', default=None)
    parser.add_argument('--decay_rate', type=float, default=1e-4)
    parser.add_argument('--npoint', type=int, default=2048)
    parser.add_argument('--normal', action='store_true')
    parser.add_argument('--step_size', type=int, default=20)
    parser.add_argument('--lr_decay', type=float, default=0.5)
    parser.add_argument('--eval_seed', type=int, default=42, help='fixed validation sampling and model evaluation seed')
    parser.add_argument('--num_workers', type=int, default=10, help='train/val DataLoader worker processes; use 0 to disable multiprocessing')
    return parser.parse_args(argv)


def inplace_relu(module):
    if isinstance(module, torch.nn.ReLU):
        module.inplace = True


def weights_init(module):
    if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
        torch.nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)


def main(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    experiment = ROOT / 'log' / 'part_seg' / (args.log_dir or datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))
    with ExperimentRun(experiment, 'train', args) as run:
        log = run.logger.info
        if not torch.cuda.is_available():
            raise RuntimeError('Training requires CUDA')
        if args.batch_size < 2 or args.epoch < 1 or args.step_size < 1 or args.num_workers < 0:
            raise ValueError('Use batch_size >= 2, epoch >= 1, step_size >= 1 and num_workers >= 0')
        device = torch.device('cuda:0')
        root = ROOT / 'data/shapenetcore_partanno_segmentation_benchmark_v0_normal'
        train_data = PartNormalDataset(root=root, split='train', npoints=args.npoint, normal_channel=args.normal, eval_seed=args.eval_seed)
        val_data = PartNormalDataset(root=root, split='val', npoints=args.npoint, normal_channel=args.normal, eval_seed=args.eval_seed)
        train_loader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
        val_loader = torch.utils.data.DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        if not len(train_loader) or not len(val_loader):
            raise ValueError('Empty train/val loader; check data and batch size')
        run.update(data=train_data.split_summary, eval_sampling=val_data.eval_sampling,
                   dataset_sizes={'train': len(train_data), 'val': len(val_data)},
                   training_drop_last=True)
        log('PARAMETER %s', json.dumps(vars(args), ensure_ascii=False))
        log('SPLIT_PROTOCOL %s', json.dumps(train_data.split_summary, sort_keys=True))
        log('VAL_SAMPLING %s', json.dumps(val_data.eval_sampling, sort_keys=True))
        module = importlib.import_module(args.model)
        classifier = module.get_model(50, normal_channel=args.normal).to(device)
        criterion = module.get_loss().to(device)
        classifier.apply(inplace_relu)
        checkpoints = experiment / 'checkpoints'
        checkpoints.mkdir(exist_ok=True)
        checkpoint_path = checkpoints / 'best_model.pth'
        checkpoint = None
        if checkpoint_path.is_file():
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            if checkpoint.get('selection_split') != 'val' or checkpoint.get('split_policy') != SPLIT_POLICY:
                raise ValueError('Old trainval/test checkpoint: use a new --log_dir')
            if checkpoint.get('eval_sampling') != val_data.eval_sampling:
                raise ValueError('Use matching --eval_seed/--npoint or a new --log_dir')
            if checkpoint.get('split_fingerprints') != train_data.split_summary['membership_sha256']:
                raise ValueError('Dataset splits changed: use a new --log_dir')
            if checkpoint.get('model', args.model) != args.model or checkpoint.get('normal_channel', args.normal) != args.normal:
                raise ValueError('Model/normal setting differs from checkpoint')
            classifier.load_state_dict(checkpoint['model_state_dict'])
            start_epoch = checkpoint['epoch']
            run.update(initial_checkpoint={'path': str(checkpoint_path), 'sha256': file_sha256(checkpoint_path),
                                           'epoch_zero_based': start_epoch, 'mode': 'weights_only_replay_saved_epoch'})
            log('Use pretrain model (val-selected; weights-only initialization, optimizer is new)')
        else:
            start_epoch = 0
            classifier.apply(weights_init)
            run.update(initial_checkpoint=None)
            log('No existing model, starting training from scratch')
        source_dir = run.directory / 'sources'
        for relative in run.config['code']['sha256']:
            destination = source_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, destination)
        # Preserve the familiar model snapshot beside the checkpoint directory.
        shutil.copyfile(ROOT / 'models' / f'{args.model}.py', experiment / f'{args.model}.py')
        optimizer = (torch.optim.Adam(classifier.parameters(), lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.decay_rate)
                     if args.optimizer == 'Adam' else torch.optim.SGD(classifier.parameters(), lr=args.learning_rate, momentum=0.9))
        best_score = float(checkpoint['val_instance_avg_iou']) if checkpoint else -1.0
        best_epoch = int(checkpoint['epoch']) + 1 if checkpoint else None
        run.update(start_epoch_zero_based=start_epoch, historical_best_val_instance_miou=best_score if checkpoint else None)
        for epoch in range(start_epoch, args.epoch):
            started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            lr = max(args.learning_rate * args.lr_decay ** (epoch // args.step_size), 1e-5)
            momentum = max(0.1 * 0.5 ** (epoch // args.step_size), 0.01)
            for group in optimizer.param_groups:
                group['lr'] = lr
            for layer in classifier.modules():
                if isinstance(layer, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                    layer.momentum = momentum
            train = train_epoch(classifier, criterion, optimizer, train_loader, device)
            val, categories, _, _ = evaluate(classifier, criterion, val_loader, device, args.eval_seed)
            is_best = val['instance_miou'] >= best_score
            if is_best:
                best_score, best_epoch = val['instance_miou'], epoch + 1
                torch.save({'epoch': epoch, 'train_acc': train['accuracy'], 'train_loss': train['loss'],
                            'val_acc': val['accuracy'], 'val_loss': val['loss'],
                            'val_class_avg_iou': val['class_miou'], 'val_instance_avg_iou': val['instance_miou'],
                            'class_avg_iou': val['class_miou'], 'inctance_avg_iou': val['instance_miou'],
                            'selection_split': 'val', 'split_policy': SPLIT_POLICY,
                            'split_fingerprints': train_data.split_summary['membership_sha256'],
                            'eval_sampling': val_data.eval_sampling, 'model': args.model, 'normal_channel': args.normal,
                            'logging_run_id': run.run_id, 'model_state_dict': classifier.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict()}, checkpoint_path)
            row = {'epoch': epoch + 1, 'learning_rate': lr, 'bn_momentum': momentum,
                   'train_loss': train['loss'], 'train_nll_loss': train['nll_loss'], 'train_accuracy': train['accuracy'],
                   'val_loss': val['loss'], 'val_nll_loss': val['nll_loss'], 'val_accuracy': val['accuracy'],
                   'val_class_accuracy': val['class_accuracy'], 'val_class_miou': val['class_miou'],
                   'val_instance_miou': val['instance_miou'], 'train_objects': train['objects'], 'train_points': train['points'],
                   'val_objects': val['objects'], 'val_points': val['points'], 'train_seconds': train['seconds'],
                   'val_seconds': val['seconds'], 'epoch_seconds_before_plotting': time.perf_counter() - started,
                   'peak_cuda_allocated_mb': torch.cuda.max_memory_allocated() / 1024 ** 2,
                   'is_best': is_best, 'best_epoch': best_epoch, 'best_val_instance_miou': best_score}
            run.record_epoch(row, categories)
            run.update(best_epoch=best_epoch, best_val_instance_miou=best_score, completed_epochs=len(run.rows))
            log('Epoch %d/%d | train loss %.6f acc %.5f | val loss %.6f acc %.5f class mIoU %.5f instance mIoU %.5f | train %.1fs val %.1fs | best=%s',
                epoch+1, args.epoch, train['loss'], train['accuracy'], val['loss'], val['accuracy'],
                val['class_miou'], val['instance_miou'], train['seconds'], val['seconds'], is_best)
            for category, values in sorted(categories.items()):
                log('val category %s: IoU=%s objects=%d', category, values['iou'], values['count'])
        log('Best val Instance mIoU %.6f at epoch %s; figures: %s', best_score, best_epoch, experiment / 'figures')


if __name__ == '__main__':
    main(parse_args())
