import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import demo  # noqa: E402

JSON = {'Content-Type': 'application/json'}


class DemoTest(unittest.TestCase):
    """The page's server over an empty directory, then over one whose files are all there but whose service cannot run."""

    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.services = demo.Local(self.data, None, 0)
        self.addCleanup(self.services.close)
        self.server = demo.serve(self.services, 0)
        threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .02}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def ask(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_address[1], timeout=10)
        self.addCleanup(connection.close)
        connection.request(method, path, body, headers or {})
        answer = connection.getresponse()
        return answer.status, answer.read()

    def install(self, script):
        """Every file the page looks for, with SCRIPT as the service's Python."""
        site = self.data / 'venv/lib/python3.12/site-packages'
        files = [self.data / 'models' / folder / weights for folder, weights in demo.MODELS.values()]
        files += [self.data / 'models' / f for f in demo.TRANSLATING_FILES] + [self.data / 'models/Multilingual-kimodo-2026-12-24' / f for f in demo.ENCODER_FILES]
        for f in files + [site / m / '__init__.py' for m in demo.MODELS] + [self.data / 'venv/bin/python3']:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.touch()
        python = self.data / 'venv/bin/python3'
        python.write_text(f'#!/bin/sh\n{script}\n')
        python.chmod(0o755)

    def test_the_page_is_served_and_nothing_beside_it(self):
        self.assertIn(b'<!DOCTYPE html>', self.ask('GET', '/')[1])
        self.assertEqual(self.ask('GET', '/examples/index.json')[0], 200)
        for path in ('/../demo.py', '/../motion/server.py', '/examples', '/none'):
            self.assertEqual(self.ask('GET', path)[0], 404, path)

    def test_another_site_cannot_use_the_service(self):
        body = json.dumps({'model': 'ardy', 'encoder': 'multilingual'})
        self.assertEqual(self.ask('GET', '/api/status', headers={'Host': 'example.com'})[0], 403)
        self.assertEqual(self.ask('POST', '/api/start', body, {**JSON, 'Host': 'example.com'})[0], 403)
        self.assertEqual(self.ask('POST', '/api/start', body, {'Content-Type': 'text/plain'})[0], 415)

    def test_what_is_not_installed_is_said_and_not_started(self):
        status = json.loads(self.ask('GET', '/api/status')[1])
        self.assertFalse(any(status['models'].values()) or any(status['encoders'].values()))
        self.assertEqual(self.ask('POST', '/api/start', json.dumps({'model': 'ardy', 'encoder': 'multilingual'}), JSON)[0], 409)
        self.assertEqual(self.ask('POST', '/api/generate', json.dumps({'model': 'ardy', 'encoder': 'multilingual', 'prompt': 'a'}), JSON)[0], 409)

    def test_a_service_that_stops_tells_why_and_can_be_started_again(self):
        self.install('echo "no room on the graphics chip"; exit 3')
        for _ in range(2):
            self.assertEqual(self.ask('POST', '/api/start', json.dumps({'model': 'ardy', 'encoder': 'multilingual'}), JSON)[0], 202)
            for _ in range(100):
                service = json.loads(self.ask('GET', '/api/status')[1])['services']['ardy/multilingual']
                if service['state'] != 'starting':
                    break
                time.sleep(.05)
            self.assertEqual(service, {'state': 'failed', 'error': 'no room on the graphics chip'})

    def test_a_stranger_on_the_service_port_does_not_break_the_page(self):
        self.install('exec sleep 60')
        self.services.port = self.server.server_address[1]  # this page's own server, which knows no /v1/health
        self.services.start('ardy', 'multilingual')
        status, body = self.ask('GET', '/api/status')
        self.assertEqual((status, json.loads(body)['services']['ardy/multilingual']['state']), (200, 'starting'))

    def test_one_motion_model_runs_at_a_time(self):
        self.install('exec sleep 60')
        for model, encoder in (('ardy', 'multilingual'), ('ardy', 'translating')):
            self.services.start(model, encoder)
        old = [s.process for s in self.services.services.values()]
        self.services.start('kimodo', 'multilingual')
        self.assertEqual(list(self.services.services), [('kimodo', 'multilingual')])
        self.assertTrue(all(p.poll() is not None for p in old))

    def test_a_connected_service_that_does_not_answer_is_reported(self):
        with mock.patch.object(demo, 'call', side_effect=ConnectionRefusedError('refused')):
            status = demo.Connected('http://127.0.0.1:9', 'token').status()
        self.assertIn('refused', status['error'])
        self.assertFalse(any(status['models'].values()))


if __name__ == '__main__':
    unittest.main()
