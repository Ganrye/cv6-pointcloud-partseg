"""Run the frozen A/B training plan sequentially as a normal background job."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / 'log/p2_jobs'


def write_state(state):
    state['updated_utc'] = datetime.now(timezone.utc).isoformat()
    temporary = JOB / 'state.json.tmp'
    temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
    temporary.replace(JOB / 'state.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--resume', action='store_true', help='resume unfinished A/B experiments from last')
    parser.add_argument('--deadline_utc', default=None, help='automatic batch-safe pause time, ISO UTC')
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError('epochs must be positive')
    JOB.mkdir(parents=True, exist_ok=True)
    pause_file = JOB / 'PAUSE_REQUESTED'
    deadline = (datetime.fromisoformat(args.deadline_utc.replace('Z', '+00:00')).timestamp()
                if args.deadline_utc else None)
    files = ['train_partseg.py', 'partseg/training_state.py', 'partseg/partseg_engine.py',
             'partseg/experiment_utils.py', 'data_utils/provider.py', 'data_utils/ShapeNetDataLoader.py']
    files += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / 'models').glob('*.py'))]

    def hashes():
        return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}

    frozen = hashes()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    state = {'status': 'running', 'runner_pid': os.getpid(), 'child_pid': None,
             'commit': commit, 'training_source_sha256': frozen, 'epochs': args.epochs,
             'protocol': {'model': 'pointnet_part_seg', 'npoint': 2048, 'batch_size': 16,
                          'seed': 42, 'eval_seed': 42, 'num_workers': 0,
                          'optimizer': 'Adam', 'learning_rate': 0.001,
                          'step_size': 20, 'lr_decay': 0.5, 'deterministic': False},
             'experiments': [], 'scope': 'train/val only; final test is a separate step', 'deadline_utc': args.deadline_utc, 'pause_file': str(pause_file)}
    write_state(state)
    try:
        for name, normal in [('A_xyz_seed42_20261026', False), ('B_normal_seed42_20261026', True)]:
            if pause_file.exists() or (deadline is not None and datetime.now(timezone.utc).timestamp() >= deadline):
                state['status'] = 'paused'
                write_state(state)
                return 75
            if hashes() != frozen:
                raise RuntimeError('Training source changed during the job; review before continuing')
            experiment = ROOT / 'log/part_seg' / name
            last = experiment / 'checkpoints/last_model.pth'
            command = [sys.executable, '-u', 'train_partseg.py', '--model', 'pointnet_part_seg',
                       '--epoch', str(args.epochs), '--batch_size', '16', '--npoint', '2048',
                       '--seed', '42', '--eval_seed', '42', '--num_workers', '0', '--log_dir', name]
            command.extend(['--checkpoint_steps', '100', '--pause_file', str(pause_file)])
            if args.deadline_utc:
                command.extend(['--deadline_utc', args.deadline_utc])
            if normal:
                command.append('--normal')
            row = {'name': name, 'normal': normal, 'command': command, 'status': 'pending'}
            state['experiments'].append(row)
            if last.exists() and args.resume:
                checkpoint = torch.load(last, map_location='cpu', weights_only=False)
                if checkpoint['next_epoch'] >= args.epochs:
                    row['status'] = 'already_completed'
                    write_state(state)
                    continue
                command.append('--resume')
            console = JOB / f'{name}.console.log'
            row.update(status='running', console=str(console), started_utc=datetime.now(timezone.utc).isoformat())
            env = os.environ.copy()
            env.update(PYTHONUTF8='1', OMP_NUM_THREADS='8')
            with console.open('a', encoding='utf-8') as output:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                state['child_pid'] = child.pid
                write_state(state)
                code = child.wait()
            row.update(returncode=code, status=('completed' if code == 0 else 'paused' if code == 75 else 'failed'),
                       ended_utc=datetime.now(timezone.utc).isoformat())
            state['child_pid'] = None
            write_state(state)
            if code == 75:
                state['status'] = 'paused'
                write_state(state)
                return 75
            if code:
                raise RuntimeError(f'{name} failed with exit code {code}; inspect {console}')
        state['status'] = 'completed'
        write_state(state)
    except BaseException as error:
        state.update(status='failed', error=str(error))
        write_state(state)
        raise


if __name__ == '__main__':
    raise SystemExit(main() or 0)
