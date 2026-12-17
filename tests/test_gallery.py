"""Check the static gallery and the local read-only API."""
from collections import Counter
import json
from http.server import ThreadingHTTPServer
import threading
import unittest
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
        self.assertEqual(meta['pairs'], [[0, 2], [1, 3], [0, 1]])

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
