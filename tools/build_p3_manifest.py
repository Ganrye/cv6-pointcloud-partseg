"""Hash the P3 result tree, normalizing text line endings for Git portability."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/p3_20261029'


def main():
    manifest={}
    for path in sorted(RESULTS.rglob('*')):
        if not path.is_file() or path.name=='MANIFEST.json':continue
        data=path.read_bytes()
        text=path.suffix.lower() in ('.md','.csv','.json','.txt')
        if text:data=data.replace(b'\r\n',b'\n')
        manifest[path.relative_to(RESULTS).as_posix()]={'sha256':hashlib.sha256(data).hexdigest(),
            'normalization':'CRLF-to-LF' if text else 'binary'}
    (RESULTS/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'Manifest covers {len(manifest)} result files.')


if __name__=='__main__':main()
