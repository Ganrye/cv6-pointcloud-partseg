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
from partseg.experiment_utils import ExperimentRun, file_sha256
from partseg.partseg_engine import train_epoch, evaluate
from partseg.training_state import (seed_training, seed_worker, capture_rng_state,
                            restore_rng_state, atomic_save, validate_resume, ResumableBatchSampler)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'models'))


def parse_args(argv=None):
    mode = argparse.ArgumentParser(add_help=False)
    mode.add_argument('--model')
    model = mode.parse_known_args(argv)[0].model
    if model == 'pointnet_part_seg_b':
        from partseg.acceptance_training import parse_acceptance_args
        return parse_acceptance_args(argv)
    if model in ('pointnet_part_seg_fusion', 'pointnet_part_seg_normal_fusion'):
        from partseg.fusion_training import parse_fusion_args
        return parse_fusion_args(argv)
    parser = argparse.ArgumentParser('Train ShapeNetPart with independent validation')
    parser.add_argument('--model', default='pointnet_part_seg',
                        help='use --model pointnet_part_seg_fusion --help for final gate training')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epoch', type=int, default=251)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--optimizer', choices=('Adam', 'SGD'), default='Adam')
    parser.add_argument('--log_dir', default=None)
    parser.add_argument('--decay_rate', type=float, default=1e-4)
    parser.add_argument('--npoint', type=int, default=2048)
    parser.add_argument('--normal', action='store_true')
    parser.add_argument('--step_size', type=int, default=20)
    parser.add_argument('--lr_decay', type=float, default=0.5)
    parser.add_argument('--eval_seed', type=int, default=42, help='fixed validation sampling and model evaluation seed')
    parser.add_argument('--seed', type=int, default=42, help='training initialization, shuffle, sampling and augmentation seed')
    parser.add_argument('--resume', action='store_true', help='restore last_model.pth at the next epoch; keep training settings unchanged')
    parser.add_argument('--deterministic', action='store_true', help='require deterministic PyTorch kernels; unsupported operations raise errors')
    parser.add_argument('--num_workers', type=int, default=10, help='train/val DataLoader worker processes; use 0 to disable multiprocessing')
    parser.add_argument('--checkpoint_steps', type=int, default=0, help='save last every N batches; requires num_workers=0')
    parser.add_argument('--pause_file', default=None, help='save and pause after the current completed batch when this file exists')
    parser.add_argument('--deadline_utc', default=None, help='ISO UTC deadline for batch-boundary automatic pause')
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
    if args.model == 'pointnet_part_seg_b':
        from partseg.acceptance_training import train_acceptance
        return train_acceptance(args)
    if args.model in ('pointnet_part_seg_fusion', 'pointnet_part_seg_normal_fusion'):
        from partseg.fusion_training import train_fusion
        return train_fusion(args)
    seed_training(args.seed, args.deterministic)
    deadline = None
    if args.deadline_utc:
        from datetime import timezone
        value = datetime.fromisoformat(args.deadline_utc.replace('Z', '+00:00'))
        if value.tzinfo is None:
            raise ValueError('--deadline_utc must include a timezone')
        deadline = value.timestamp()
    if args.checkpoint_steps < 0:
        raise ValueError('checkpoint_steps must be nonnegative')
    if (args.checkpoint_steps or args.pause_file or deadline is not None) and args.num_workers != 0:
        raise ValueError('Batch checkpoint/pause requires --num_workers 0 to avoid prefetch cursor ambiguity')
    experiment = ROOT / 'log' / 'part_seg' / (args.log_dir or datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))
    checkpoint_path = experiment / 'checkpoints' / 'best_model.pth'
    last_path = experiment / 'checkpoints' / 'last_model.pth'
    if args.resume:
        if not args.log_dir or not last_path.is_file():
            raise ValueError('--resume requires --log_dir with an existing last_model.pth')
    elif checkpoint_path.exists() or last_path.exists():
        raise FileExistsError('Existing weights: use a new --log_dir or explicitly pass --resume')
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
        train_generator = torch.Generator().manual_seed(args.seed)
        val_generator = torch.Generator().manual_seed(args.eval_seed)
        train_sampler = ResumableBatchSampler(train_data, args.batch_size, train_generator)
        train_loader = torch.utils.data.DataLoader(train_data, batch_sampler=train_sampler,
                        num_workers=args.num_workers, generator=train_generator, worker_init_fn=seed_worker)
        val_loader = torch.utils.data.DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, generator=val_generator, worker_init_fn=seed_worker)
        if not len(train_loader) or not len(val_loader):
            raise ValueError('Empty train/val loader; check data and batch size')
        run.update(data=train_data.split_summary, eval_sampling=val_data.eval_sampling,
                   dataset_sizes={'train': len(train_data), 'val': len(val_data)},
                   training_drop_last=True,
                   reproducibility={'training_seed': args.seed, 'evaluation_seed': args.eval_seed,
                                    'deterministic_algorithms': args.deterministic,
                                    'resume_boundary': 'completed_batch' if args.num_workers == 0 else 'completed_epoch'})
        log('PARAMETER %s', json.dumps(vars(args), ensure_ascii=False))
        log('SPLIT_PROTOCOL %s', json.dumps(train_data.split_summary, sort_keys=True))
        log('VAL_SAMPLING %s', json.dumps(val_data.eval_sampling, sort_keys=True))
        module = importlib.import_module(args.model)
        classifier = module.get_model(50, normal_channel=args.normal).to(device)
        criterion = module.get_loss().to(device)
        classifier.apply(inplace_relu)
        checkpoints = experiment / 'checkpoints'
        checkpoints.mkdir(exist_ok=True)
        checkpoint = None
        if args.resume:
            checkpoint = torch.load(last_path, map_location='cpu', weights_only=False)
            validate_resume(checkpoint, args, train_data, val_data.eval_sampling, SPLIT_POLICY)
            classifier.load_state_dict(checkpoint['model_state_dict'])
            start_epoch = checkpoint['next_epoch']
            if args.epoch <= start_epoch:
                raise ValueError('--epoch must exceed the number of completed epochs')
            run.update(initial_checkpoint={'path': str(last_path), 'sha256': file_sha256(last_path),
                                           'completed_epochs': start_epoch, 'mode': 'full_epoch_resume'})
            log('Resume after %d completed epochs; saved phase=%s', start_epoch, checkpoint.get('phase', 'epoch_end'))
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
        if checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            restore_rng_state(checkpoint['rng_state'], train_generator)
            val_generator.set_state(checkpoint['val_loader_rng'].cpu())
        best_score = float(checkpoint['best_val_instance_miou']) if checkpoint else -1.0
        best_epoch = checkpoint['best_epoch'] if checkpoint else None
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
            resume_progress = checkpoint.get('train_progress') if checkpoint and epoch == start_epoch else None
            if resume_progress is not None:
                train_sampler.load_state_dict(checkpoint['train_batch_state'])

            def checkpoint_batch(progress):
                stop = ((args.pause_file and Path(args.pause_file).exists()) or
                        (deadline is not None and time.time() >= deadline))
                periodic = args.checkpoint_steps and train_sampler.next_batch % args.checkpoint_steps == 0
                if stop or periodic:
                    partial = {
                        'epoch': epoch, 'next_epoch': epoch, 'resume_version': 2,
                        'training_args': vars(args).copy(), 'phase': 'train_batch',
                        'best_epoch': best_epoch, 'best_val_instance_miou': best_score,
                        'selection_split': 'val', 'split_policy': SPLIT_POLICY,
                        'split_fingerprints': train_data.split_summary['membership_sha256'],
                        'eval_sampling': val_data.eval_sampling, 'model': args.model,
                        'normal_channel': args.normal, 'logging_run_id': run.run_id,
                        'model_state_dict': classifier.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'rng_state': capture_rng_state(train_generator),
                        'val_loader_rng': val_generator.get_state(),
                        'train_batch_state': train_sampler.state_dict(), 'train_progress': progress,
                    }
                    atomic_save(partial, last_path)
                if stop:
                    run.update(status='paused', paused_epoch=epoch + 1,
                               completed_batches=train_sampler.next_batch,
                               pause_checkpoint=str(last_path))
                    log('PAUSED after epoch %d batch %d/%d; resume continues at the next batch',
                        epoch + 1, train_sampler.next_batch, len(train_loader))
                return bool(stop)

            train = train_epoch(classifier, criterion, optimizer, train_loader, device,
                                progress=resume_progress, on_batch_end=checkpoint_batch)
            if train.get('paused'):
                return 75
            val, categories, _, _ = evaluate(classifier, criterion, val_loader, device, args.eval_seed)
            is_best = val['instance_miou'] > best_score
            if is_best:
                best_score, best_epoch = val['instance_miou'], epoch + 1
            state = {'epoch': epoch, 'next_epoch': epoch + 1, 'resume_version': 2, 'phase': 'epoch_end',
                            'training_args': vars(args).copy(),
                            'best_epoch': best_epoch, 'best_val_instance_miou': best_score,
                            'train_acc': train['accuracy'], 'train_loss': train['loss'],
                            'val_acc': val['accuracy'], 'val_loss': val['loss'],
                            'val_class_avg_iou': val['class_miou'], 'val_instance_avg_iou': val['instance_miou'],
                            'class_avg_iou': val['class_miou'], 'inctance_avg_iou': val['instance_miou'],
                            'selection_split': 'val', 'split_policy': SPLIT_POLICY,
                            'split_fingerprints': train_data.split_summary['membership_sha256'],
                            'eval_sampling': val_data.eval_sampling, 'model': args.model, 'normal_channel': args.normal,
                            'logging_run_id': run.run_id, 'model_state_dict': classifier.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'rng_state': capture_rng_state(train_generator),
                            'val_loader_rng': val_generator.get_state()}
            if is_best:
                atomic_save(state, checkpoint_path)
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
            train_sampler.reset_epoch()
            # Plotting/logging have completed; save their final RNG boundary as well.
            state['rng_state'] = capture_rng_state(train_generator)
            state['val_loader_rng'] = val_generator.get_state()
            atomic_save(state, last_path)
        log('Best val Instance mIoU %.6f at epoch %s; figures: %s', best_score, best_epoch, experiment / 'figures')


if __name__ == '__main__':
    raise SystemExit(main(parse_args()) or 0)
