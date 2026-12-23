"""Check the static gallery and the local read-only API."""
from collections import Counter
import base64
import gzip
import json
from http.server import ThreadingHTTPServer
import threading
import unittest
import numpy as np
from urllib.error import HTTPError
from urllib.request import urlopen

from tools.viewer.export_p3_html import OFFLINE, representative_ids, standalone_template
from tools.viewer.view_p3 import ROOT, make_handler


class FakeGallery:
    objects=[{'object_id':'folder/a'}]
    def metadata(self):
        return {'objects':[{'object_id':'folder/a'}]}

    def cloud(self,identity):
        if identity!='folder/a':
            raise KeyError(identity)
        return {'points':[[0,0,0]],'truth':[0],'xyz':[0],'normals':[1]}


class GalleryTests(unittest.TestCase):
    def test_extra_examples_preserve_quantiles_and_add_high_scores(self):
        first = {i: {'category': 'Bag', 'iou': 0.1} for i in range(13)}
        second = {i: {'iou': i / 12} for i in first}
        original = {0, 3, 6, 9, 12}
        self.assertEqual(representative_ids(first, second, 5), original)
        self.assertEqual(representative_ids(first, second, 10), original | {11, 10, 8, 7, 5})
        self.assertEqual(representative_ids(first, second, 0), set(first))

    def test_pages_export(self):
        page = (ROOT / 'docs/index.html').read_text(encoding='utf-8')
        head, tail = standalone_template()
        self.assertTrue(page.startswith(head.replace('<title>', '<title>离线版 · ')))
        self.assertTrue(page.endswith(OFFLINE + tail))
        self.assertNotIn('/api/', page)
        self.assertNotIn('<script src=', page)
        index = page.split('<script id="gallery-index" type="application/json">', 1)[1]
        meta = json.loads(index.split('</script>', 1)[0])
        counts = Counter(row['category'] for row in meta['objects'])
        self.assertEqual(len(counts), 16)
        self.assertEqual(set(counts.values()), {10})
        self.assertEqual(len({row['object_id'] for row in meta['objects']}), 160)
        self.assertEqual(page.count('<script id="cloud-'), 160)
        self.assertEqual(meta['method'], 'shared_shape')
        self.assertEqual(meta['pairs'], [[0, 2], [3, 5]])
        self.assertEqual(meta['tables'], [[0, 1, 2], [3, 4, 5]])
        self.assertEqual(meta['routes'], ['仅 XYZ', 'XYZ + 法向量'])
        self.assertEqual([meta['models'][right][1] for _, right in meta['pairs']],
                         ['四专家门控与双分支几何融合', '四专家门控与镜像校正'])
        self.assertEqual([round(r['instance'] * 100, 4) for r in meta['metrics'][3:]],
                         [83.8679, 84.4289, 85.1946])
        self.assertEqual([meta['metrics'][5][k] for k in ('missed', 'absent_fp')], [193, 175])
        self.assertEqual((meta['total'], meta['small']), (2874, 681))
        self.assertEqual(len(meta['parts']), 50)
        self.assertEqual([round(r['instance'] * 100, 3) for r in meta['metrics'][:3]],
                         [82.801, 84.198, 85.534])
        final = meta['metrics'][2]
        self.assertEqual((final['missed'], final['absent_fp']), (218, 106))
        self.assertEqual(round(final['small'] * 100, 3), 44.482)
        for i, block in enumerate(page.split('<script id="cloud-')[1:]):
            row = meta['objects'][i]
            self.assertTrue(block.startswith(f'{i}"'))
            raw = gzip.decompress(base64.b64decode(block.split('>', 1)[1].split('<', 1)[0], validate=True))
            self.assertEqual(len(raw), (13 + len(meta['models'])) * 2048)
            truth, *labels = np.frombuffer(raw, dtype='u1', offset=12 * 2048).reshape(-1, 2048)
            parts = [p['part'] for p in meta['parts'] if p['category'] == row['category']]
            self.assertTrue(np.isin([truth, *labels], parts).all())
            for pred, score in zip(labels, row['scores'], strict=True):
                ious = []
                for part in parts:
                    gt, found = truth == part, pred == part
                    union = (gt | found).sum()
                    ious.append((gt & found).sum() / union if union else 1.)
                self.assertAlmostEqual(np.mean(ious), score)
            for (a, b), changes in zip(meta['pairs'], row['changes'], strict=True):
                before, after = labels[a] == truth, labels[b] == truth
                self.assertEqual(changes, [(~before & after).sum(), (before & ~after).sum()])

    def test_demo_uses_the_same_four_expert_labels_as_pages(self):
        page = (ROOT / 'docs/index.html').read_text(encoding='utf-8')
        meta = json.loads(page.split('<script id="gallery-index" type="application/json">', 1)[1].split('</script>', 1)[0])
        demo = (ROOT / 'assets/demo_samples.js').read_text(encoding='utf-8')
        data = json.loads(demo.split('const dataset = ', 1)[1].strip().removesuffix(';'))
        indices = [i for pair in meta['pairs'] for i in pair]
        self.assertEqual(data['runIds'], [meta['runIds'][i] for i in indices])
        self.assertEqual(data['models'], [meta['models'][i][1:] for _, i in meta['pairs']])
        self.assertEqual(data['metrics'], [[meta['metrics'][i][k] for k in ('instance','category','small')]
                                           for i in indices])
        clouds = page.split('<script id="cloud-')[1:]
        slots = {row['object_id']: i for i, row in enumerate(meta['objects'])}
        self.assertEqual(len(data['categories']), 16)
        for group in data['categories'].values():
            self.assertEqual(len(group['cases']), 3)
            for case in group['cases']:
                block = clouds[slots[case['id']]]
                raw = gzip.decompress(base64.b64decode(block.split('>', 1)[1].split('<', 1)[0], validate=True))
                sets = np.frombuffer(raw, dtype='u1', offset=12 * 2048).reshape(-1, 2048)
                packed = base64.b64decode(case['data'], validate=True)
                shown = np.frombuffer(packed, dtype='u1', offset=6 * 2048).reshape(-1, 2048)
                np.testing.assert_array_equal(shown, sets[[0] + [k+1 for k in indices]])

    def test_local_routes(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(FakeGallery()))
        worker=threading.Thread(target=server.serve_forever,daemon=True)
        worker.start()
        base=f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(base+'/api/health',timeout=3) as r:
                self.assertEqual(json.load(r),{'service':'p3-gallery','objects':1})
            with urlopen(base+'/api/metadata',timeout=3) as r:
                self.assertEqual(json.load(r)['objects'][0]['object_id'],'folder/a')
            with urlopen(base+'/api/cloud?id=folder%2Fa',timeout=3) as r:
                self.assertEqual(json.load(r)['normals'],[1])
            for path in ['/api/cloud?id=missing','/../../.git/config','/api/not-a-route']:
                with self.assertRaises(HTTPError) as error:
                    urlopen(base+path,timeout=3)
                self.assertEqual(error.exception.code,404)
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=3)


if __name__=='__main__':
    unittest.main()
