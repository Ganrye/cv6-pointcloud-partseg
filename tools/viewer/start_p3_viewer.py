"""Start/reuse a detached local viewer, wait for readiness, then open the browser."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
import webbrowser

ROOT=Path(__file__).resolve().parents[2]


def health(url):
    try:
        with urlopen(url+'/api/health',timeout=1) as response:
            return json.load(response)
    except (OSError,URLError,ValueError):
        return None


def ensure_running(port=8766, timeout=20):
    if not 1 <= port <= 65535:
        raise ValueError('Port must be between 1 and 65535')
    url=f'http://127.0.0.1:{port}'
    current=health(url)
    if current and current.get('service')=='p3-gallery':
        return url,current
    logs=ROOT/'log'/'p3_viewer'
    logs.mkdir(parents=True,exist_ok=True)
    stdout=logs/f'{port}.stdout.log'
    stderr=logs/f'{port}.stderr.log'
    flags=(subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS) if os.name=='nt' else 0
    with stdout.open('ab') as out,stderr.open('ab') as err:
        process=subprocess.Popen([sys.executable,'-u','-m','tools.viewer.view_p3','--port',str(port)],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=err,close_fds=True,
            creationflags=flags,start_new_session=os.name!='nt')
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        current=health(url)
        if current and current.get('service')=='p3-gallery':
            return url,current
        if process.poll() is not None:
            raise RuntimeError(f'Viewer exited. Details: {stderr}')
        time.sleep(.25)
    raise RuntimeError(f'Viewer did not become ready. Details: {stderr}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8766)
    parser.add_argument('--no_browser',action='store_true')
    args=parser.parse_args()
    try:
        url,info=ensure_running(args.port)
        print(f"Ready: {url} ({info['objects']} objects)")
        if not args.no_browser:
            webbrowser.open(url)
    except (OSError,ValueError,RuntimeError) as error:
        print(str(error),file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
