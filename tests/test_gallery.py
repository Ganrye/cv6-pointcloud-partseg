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
        self.assertEqual(meta['pairs'], [[0, 2], [3, 4]])
        self.assertEqual(meta['routes'], ['仅 XYZ', 'XYZ + 法向量'])
        self.assertEqual([meta['models'][right][1] for _, right in meta['pairs']],
                         ['四专家门控与双分支几何融合', '局部复判 + MLP 裁决'])
        self.assertEqual([round(r['instance'] * 100, 3) for r in meta['metrics'][3:]],
                         [83.868, 84.429])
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
