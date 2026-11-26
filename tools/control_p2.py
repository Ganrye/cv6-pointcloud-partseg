"""Local pause/resume controls for the P2 job; no external services or scheduling."""
import argparse
import ctypes
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / 'log/p2_jobs'


def alive(pid):
    if not pid:
        return False
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
    finally:
        kernel.CloseHandle(handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('status', 'pause', 'resume'))
    parser.add_argument('--minutes', type=float, default=75, help='resume for this many minutes before safe pause')
    parser.add_argument('--deadline_utc', default=None, help='explicit UTC stop time, overrides minutes')
    args = parser.parse_args()
    JOB.mkdir(parents=True, exist_ok=True)
    state_path, flag = JOB / 'state.json', JOB / 'PAUSE_REQUESTED'
    state = json.loads(state_path.read_text(encoding='utf-8-sig')) if state_path.exists() else {}
    if args.action == 'status':
        print(json.dumps({'status': state.get('status'), 'deadline_utc': state.get('deadline_utc'),
                          'runner_alive': alive(state.get('runner_pid')),
                          'training_alive': alive(state.get('child_pid')),
                          'experiments': state.get('experiments', []), 'pause_requested': flag.exists()}, indent=2))
    elif args.action == 'pause':
        flag.write_text('User requested pause after the current completed batch.\n', encoding='utf-8')
        print('Pause requested. Wait for status=paused before shutting down.')
    else:
        if alive(state.get('runner_pid')) or alive(state.get('child_pid')):
            raise RuntimeError('A recorded P2 process is still running. Do not start a duplicate job.')
        if args.minutes <= 0:
            raise ValueError('minutes must be positive')
        deadline = (datetime.fromisoformat(args.deadline_utc.replace('Z', '+00:00')) if args.deadline_utc
                    else datetime.now(timezone.utc) + timedelta(minutes=args.minutes))
        if deadline.tzinfo is None or deadline <= datetime.now(timezone.utc):
            raise ValueError('Choose a future deadline with timezone')
        if flag.exists():
            flag.unlink()
        if state_path.exists():
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            (JOB / f'state_before_{stamp}.json').write_text(
                json.dumps(state, indent=2), encoding='utf-8')
        command = [sys.executable, '-u', 'tools/run_p2_experiments.py', '--epochs', '200',
                   '--resume', '--deadline_utc', deadline.astimezone(timezone.utc).isoformat()]
        env = os.environ.copy()
        env.update(PYTHONUTF8='1', OMP_NUM_THREADS='8')
        with (JOB / 'runner.stdout.log').open('a', encoding='utf-8') as output, \
             (JOB / 'runner.stderr.log').open('a', encoding='utf-8') as errors:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=errors,
                                     stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        print(f'Background P2 runner started: PID {child.pid}; auto-pause UTC {deadline.isoformat()}')


if __name__ == '__main__':
    main()
