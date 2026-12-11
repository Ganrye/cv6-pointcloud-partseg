"""Read-only gallery API serves only known routes and known object IDs."""
import json
from http.server import ThreadingHTTPServer
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

from tools.viewer.view_p3 import make_handler


class FakeGallery:
    objects=[{'object_id':'folder/a'}]
    def metadata(self):
        return {'objects':[{'object_id':'folder/a'}]}

    def cloud(self,identity):
        if identity!='folder/a':
            raise KeyError(identity)
        return {'points':[[0,0,0]],'truth':[0],'xyz':[0],'normals':[1]}


class GalleryTests(unittest.TestCase):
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
