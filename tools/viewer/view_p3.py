"""Local, lazy-loading viewer for all paired P3 clouds; no weights or GPU needed."""
import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def gallery_template():
    template = (ROOT / 'assets/p3_gallery.html').read_text(encoding='utf-8')
    labels = (ROOT / 'assets/part_names.js').read_text(encoding='utf-8')
    return template.replace('<script src="part_names.js"></script>', f'<script>{labels}</script>')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def indexed(rows):
    result={row['object_id']:row for row in rows}
    if len(result)!=len(rows):
        raise ValueError('Duplicate object IDs')
    return result


def load_arrays(directory, entry):
    root=(directory/'all_predictions').resolve()
    path=(root/entry['file']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Prediction file is outside export directory')
    with np.load(path,allow_pickle=False) as arrays:
        return {key:arrays[key].copy() for key in ('points','truth','prediction')}


class Gallery:
    def __init__(self, results, xyz, normals):
        self.results, self.xyz, self.normals=map(Path,(results,xyz,normals))
        self.objects=read_csv(self.results/'paired_objects.csv')
        self.parts=read_csv(self.results/'category_part_comparison.csv')
        self.manifests=[indexed(read_csv(p/'all_predictions/manifest.csv')) for p in (self.xyz,self.normals)]
        self.by_id=indexed(self.objects)
        if any(m.keys()!=self.by_id.keys() for m in self.manifests):
            raise ValueError('Prediction manifests do not cover the comparison objects')
        self.object_parts={}
        for row in read_csv(self.results/'paired_object_parts.csv'):
            self.object_parts.setdefault(row['object_id'],[]).append(row)
        self.summary=json.loads((self.results/'comparison.json').read_text(encoding='utf-8'))

    def metadata(self):
        return {'objects':self.objects,'parts':self.parts,'summary':self.summary,
                'dataset_key':'|'.join(r['checkpoint_sha256'] for r in self.summary['evaluations'].values())}

    def cloud(self, identity):
        if identity not in self.by_id:
            raise KeyError(identity)
        a,b=[load_arrays(p,m[identity]) for p,m in zip((self.xyz,self.normals),self.manifests)]
        if not np.array_equal(a['points'],b['points']) or not np.array_equal(a['truth'],b['truth']):
            raise ValueError('Clouds are not aligned')
        return {'object':self.by_id[identity],'points':a['points'].tolist(),'truth':a['truth'].tolist(),
                'xyz':a['prediction'].tolist(),'normals':b['prediction'].tolist(),
                'parts':self.object_parts[identity]}


def make_handler(gallery):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route=urlparse(self.path)
            try:
                if route.path=='/':
                    content=gallery_template().encode('utf-8')
                    kind='text/html; charset=utf-8'
                elif route.path=='/api/health':
                    content=json.dumps({'service':'p3-gallery','objects':len(gallery.objects)}).encode('utf-8')
                    kind='application/json; charset=utf-8'
                elif route.path=='/api/metadata':
                    content=json.dumps(gallery.metadata(),ensure_ascii=False,allow_nan=False).encode('utf-8')
                    kind='application/json; charset=utf-8'
                elif route.path=='/api/cloud':
                    identity=parse_qs(route.query).get('id',[''])[0]
                    content=json.dumps(gallery.cloud(identity),ensure_ascii=False,allow_nan=False).encode('utf-8')
                    kind='application/json; charset=utf-8'
                else:
                    self.send_error(404)
                    return
            except KeyError:
                self.send_error(404,'Unknown object')
                return
            except (ValueError,OSError) as exc:
                self.send_error(500,str(exc))
                return
            self.send_response(200)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(content)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers()
            self.wfile.write(content)

        def log_message(self,*args):
            pass
    return Handler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results/p3_20261029')
    parser.add_argument('--xyz',type=Path)
    parser.add_argument('--normals',type=Path)
    parser.add_argument('--port',type=int,default=8766)
    args=parser.parse_args()
    comparison=json.loads((args.results/'comparison.json').read_text(encoding='utf-8'))
    gallery=Gallery(args.results,args.xyz or comparison['evaluations']['XYZ']['directory'],
                    args.normals or comparison['evaluations']['XYZ_normals']['directory'])
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(gallery))
    print(f'P3 gallery: http://127.0.0.1:{server.server_port} | {len(gallery.objects)} objects',flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__=='__main__':
    main()
