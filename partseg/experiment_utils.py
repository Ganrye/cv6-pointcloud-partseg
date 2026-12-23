"""Structured experiment records and reproducible segmentation reports."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import uuid

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_value(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def append_csv(path, row):
    path = Path(path)
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open(newline='', encoding='utf-8') as stream:
            if next(csv.reader(stream)) != list(row):
                raise ValueError(f'CSV schema differs; preserve the old file and use a new experiment: {path}')
    with path.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(json_value(row))


def write_csv(path, rows, fields):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(json_value(rows))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class ExperimentRun:
    def __init__(self, experiment, phase, args):
        self.experiment = Path(experiment)
        self.run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:6]
        self.directory = self.experiment / ('runs' if phase == 'train' else 'evaluations') / self.run_id
        self.directory.mkdir(parents=True)
        self.phase = phase
        self.started = time.perf_counter()
        self.rows = []
        self.logger = logging.getLogger('partseg.' + self.run_id)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        text_path = self.experiment / 'logs' / f'{args.model}.txt' if phase == 'train' else self.experiment / 'eval.txt'
        text_path.parent.mkdir(parents=True, exist_ok=True)
        for path in (text_path, self.directory / 'events.log'):
            handler = logging.FileHandler(path, encoding='utf-8')
            handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
            self.logger.addHandler(handler)
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(logging.Formatter('%(message)s'))
        self.logger.addHandler(console)
        try:
            commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, stderr=subprocess.DEVNULL, text=True, timeout=3).strip()
            dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True, timeout=3).strip())
        except (OSError, subprocess.SubprocessError):
            commit, dirty = None, None
        sources = ['train_partseg.py', 'test_partseg.py', 'partseg/experiment_utils.py', 'partseg/partseg_engine.py',
                   'data_utils/provider.py', 'partseg/training_state.py', 'data_utils/ShapeNetDataLoader.py', 'requirements.txt',
                   'assets/pointcloud_report.html', 'tools/analysis/analyze_results.py', 'tools/analysis/compare_evaluations.py']
        sources += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / 'models').rglob('*.py'))]
        sources += ['partseg/fusion_training.py', 'partseg/acceptance_training.py',
                    'tools/build_xyz_bank.py', 'tools/package_normal_fusion.py',
                    'tools/evaluate_normal_ablation.py']
        self.config = {
            'schema_version': 1, 'run_id': self.run_id, 'phase': phase, 'status': 'running',
            'started_utc': datetime.now(timezone.utc).isoformat(), 'args': vars(args).copy(),
            'environment': {'python': sys.version, 'platform': platform.platform(),
                            'torch': torch.__version__, 'torch_num_threads': torch.get_num_threads(),
                            'numpy': np.__version__,
                            'matplotlib': matplotlib.__version__, 'cuda_runtime': torch.version.cuda,
                            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
            'code': {'git_commit': commit, 'git_dirty': dirty,
                     'sha256': {p: file_sha256(ROOT / p) for p in sources if (ROOT / p).is_file()}},
            'metric_definitions': {'loss': 'point-weighted mean total criterion loss',
                                   'nll_loss': 'point-weighted segmentation NLL without transform regularizer',
                                   'train_accuracy': 'unrestricted argmax over 50 parts',
                                   'eval_accuracy': 'argmax restricted to the provided object category',
                                   'class_accuracy': 'mean recall of observed part labels',
                                   'class_miou': 'mean shape IoU over categories present in this evaluation',
                                   'instance_miou': 'mean shape IoU over objects; absent GT and predicted part IoU = 1'},
        }
        self.update()

    def update(self, **values):
        self.config.update(values)
        write_json(self.directory / 'config.json', self.config)

    def __enter__(self):
        self.logger.info('RUN %s (%s) -> %s', self.run_id, self.phase, self.directory)
        return self

    def __exit__(self, kind, error, traceback):
        if error is not None:
            self.logger.error('Run failed', exc_info=(kind, error, traceback))
        self.update(status='failed' if error else ('paused' if self.config.get('status') == 'paused' else 'completed'),
                    ended_utc=datetime.now(timezone.utc).isoformat(),
                    duration_seconds=time.perf_counter() - self.started,
                    error=str(error) if error else None)
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)

    def record_epoch(self, row, categories):
        row = {'run_id': self.run_id, 'timestamp_utc': datetime.now(timezone.utc).isoformat(), **row}
        append_csv(self.experiment / 'metrics.csv', row)
        append_csv(self.directory / 'history.csv', row)
        with (self.experiment / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(json_value({**row, 'val_categories': categories}), allow_nan=False) + '\n')
        self.rows.append(row)
        figures = self.directory / 'figures'
        figures.mkdir(exist_ok=True)
        plot_training(self.rows, figures / 'learning_curves.png')
        plot_categories(categories, figures / 'val_category_iou.png', 'Validation category IoU')
        latest = self.experiment / 'figures'
        latest.mkdir(exist_ok=True)
        for name in ('learning_curves.png', 'val_category_iou.png'):
            shutil.copyfile(figures / name, latest / name)


def plot_training(rows, path):
    if not rows:
        raise ValueError('No structured epoch records available; old text logs cannot supply missing losses')
    epochs = [float(row['epoch']) for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    charts = [(['train_loss', 'val_loss'], 'Total loss', False),
              (['train_accuracy', 'val_accuracy'], 'Point accuracy', True),
              (['val_class_miou', 'val_instance_miou'], 'Validation mIoU', True),
              (['learning_rate'], 'Learning rate', False)]
    for axis, (keys, title, percentage) in zip(axes.flat, charts):
        for key in keys:
            values = [float(row[key]) * (100 if percentage else 1) for row in rows]
            axis.plot(epochs, values, marker='o', markersize=3, label=key.replace('_', ' '))
        axis.set(title=title, xlabel='Epoch', ylabel='Percent' if percentage else title)
        if percentage:
            axis.set_ylim(0, 100)
        if title == 'Learning rate':
            axis.set_yscale('log')
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
        if len(set(epochs)) <= 12:
            axis.set_xticks(sorted(set(epochs)))
        else:
            axis.xaxis.get_major_locator().set_params(integer=True)
    fig.suptitle('Training session ' + str(rows[0]['run_id']))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_categories(categories, path, title):
    names = sorted(categories)
    values = [categories[name]['iou'] for name in names]
    fig, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    bars = axis.barh(names, [100 * value if value is not None else 0 for value in values], color='#2563eb')
    for bar, value in zip(bars, values):
        axis.text(min(bar.get_width() + 0.6, 96), bar.get_y() + bar.get_height() / 2,
                  f'{100 * value:.1f}%' if value is not None else 'n/a', va='center', fontsize=8)
    axis.set(xlim=(0, 105), xlabel='Mean shape IoU (%)', title=title)
    axis.invert_yaxis()
    axis.grid(axis='x', alpha=0.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def point_palette(parts):
    colors = ['#2563eb', '#f97316', '#16a34a', '#a855f7', '#e11d48', '#06b6d4']
    return {int(part): colors[i % len(colors)] for i, part in enumerate(parts)}


def plot_pointcloud(sample, path):
    points, truth, prediction = sample['points'], sample['truth'], sample['prediction']
    palette = point_palette(sample['parts'])
    colors = [[palette[int(label)] for label in labels] for labels in (truth, prediction)]
    colors.append(np.where(truth == prediction, '#cbd5e1', '#ef4444').tolist())
    fig = plt.figure(figsize=(12, 4.6), constrained_layout=True)
    center = (points.min(0) + points.max(0)) / 2
    radius = max(float(np.ptp(points, axis=0).max()) / 2, 0.01) * 1.08
    for index, (title, color) in enumerate(zip(('Ground truth', 'Prediction', 'Errors (red)'), colors), 1):
        axis = fig.add_subplot(1, 3, index, projection='3d')
        axis.scatter(*points.T, c=color, s=3, depthshade=False, rasterized=True)
        axis.set(title=title, xlim=(center[0]-radius, center[0]+radius),
                 ylim=(center[1]-radius, center[1]+radius), zlim=(center[2]-radius, center[2]+radius))
        axis.set_box_aspect((1, 1, 1))
        axis.view_init(elev=20, azim=-60, vertical_axis='y')
        axis.set_axis_off()
    handles = [Line2D([], [], color=color, marker='o', linestyle='', label=f'Part {part}') for part, color in palette.items()]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    fig.suptitle(f"{sample['category']} | {sample['object_id']} | {sample.get('selection', 'preselected')}\nAccuracy {sample['accuracy']:.1%} | shape IoU {sample['iou']:.1%} | {len(points)} sampled points")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_evaluation(run, summary, categories, shapes, samples):
    from tools.analysis.analyze_results import export_analysis
    summary = summary.copy()
    analysis = summary.pop('analysis', None)
    export_analysis(run.directory, summary, categories, shapes, analysis)
    write_json(run.directory / 'metrics.json', {'run_id': run.run_id, **summary, 'categories': categories})
    write_csv(run.directory / 'per_category.csv', [{'category': cat, **values} for cat, values in sorted(categories.items())],
              ['category', 'count', 'iou'])
    write_csv(run.directory / 'per_shape.csv', shapes, ['object_id', 'category', 'points', 'accuracy', 'iou'])
    figures, predictions = run.directory / 'figures', run.directory / 'predictions'
    figures.mkdir(exist_ok=True)
    predictions.mkdir(exist_ok=True)
    plot_categories(categories, figures / 'test_category_iou.png', 'Test category IoU')
    payload = []
    for sample in samples:
        name = sample['object_id'].replace('/', '_') + ('_' + sample['selection'] if 'selection' in sample else '')
        plot_pointcloud(sample, figures / f'{name}.png')
        np.savez_compressed(predictions / f'{name}.npz', points=sample['points'],
                            truth=sample['truth'], prediction=sample['prediction'])
        payload.append({**{k: sample[k] for k in ('object_id', 'category', 'accuracy', 'iou', 'parts')},
                        'points': sample['points'].round(6).tolist(), 'truth': sample['truth'].tolist(),
                        'prediction': sample['prediction'].tolist(), 'palette': point_palette(sample['parts']),
                        'image': f'figures/{name}.png', 'npz': f'predictions/{name}.npz'})
    template = (ROOT / 'assets' / 'pointcloud_report.html').read_text(encoding='utf-8')
    data = json.dumps(json_value({'run_id': run.run_id, 'summary': summary, 'samples': payload}), allow_nan=False).replace('</', r'<\/')
    (run.directory / 'report.html').write_text(template.replace('__REPORT_DATA__', data), encoding='utf-8')
    run.update(summary=summary, visualization_count=len(samples))
