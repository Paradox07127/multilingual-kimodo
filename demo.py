#!/usr/bin/env python3
"""Opens the demo page and runs the motion service behind it.

usage: python3 demo.py                          recorded examples, and live motions once `motion/setup_mac.py runtime` has run
       python3 demo.py --data DIR               another directory made by motion/setup_mac.py
       python3 demo.py --encoder DIR            another multilingual encoder, made by training/to_mlx.py
       python3 demo.py --connect URL --token-file FILE     a motion service that is already running (Windows, another machine)
Needs only the Python standard library. Listens on 127.0.0.1."""
import argparse
import atexit
import json
import mimetypes
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
WEB = HERE / 'web'
ENCODERS = 'Multilingual-kimodo-*'  # a folder per release, named after its day
MODELS = {'kimodo': ('Kimodo-SOMA-RP-v1.2', 'model.safetensors'),
          'ardy': ('ARDY-SOMA-RP-30FPS-KimodoRep-Horizon60', 'denoiser.safetensors')}
ENCODER_FILES = ('config.json', 'encoder.json', 'tokenizer.json', 'model.safetensors')
TRANSLATING_FILES = ('Qwen3-Embedding-0.6B/model.safetensors', 'kimodo-qwen3-0.6b-adapter/adapter.safetensors',
                     'kimodo-qwen3-0.6b-adapter/config.json', 'Qwen3.5-2B-8bit/model.safetensors')
OPTIONS = {'ardy': (), 'kimodo': ('--kimodo-text', 'shared', '--half', 'fp16', '--fast-sampler', 'on', '--default-steps', '25')}
START_S = 240.0  # from start until the model and its text encoder are loaded, on a cold disk
MAX_BODY = 1 << 16


def call(url, token, path, body=None, timeout=5.0):
    """(status, headers, body) of the motion service's answer."""
    request = urllib.request.Request(url + path, data=body, headers={'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.headers, e.read()


class Service:
    """One motion service this program started: a motion model with a text encoder."""

    def __init__(self, command, env, port, token, log):
        self.url, self.token, self.log = f'http://127.0.0.1:{port}', token, log
        self.started, self.warming, self.ready, self.error = time.monotonic(), False, False, None
        with open(log, 'wb') as out:
            self.process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)

    def state(self):
        """starting, loading (the text encoder), ready or failed."""
        if self.error or self.process.poll() is not None:
            self.error = self.error or self.tail() or f'exit code {self.process.returncode}'
            return 'failed'
        if self.ready:
            return 'ready'
        if time.monotonic() - self.started > START_S:
            self.error = f'not ready after {START_S:.0f} s\n{self.tail()}'
            self.stop()
            return 'failed'
        try:
            code, _, health = call(self.url, self.token, '/v1/health')
            if code != 200:  # another program has the port; the service will stop when it finds out
                return 'starting'
            if not self.warming:
                call(self.url, self.token, '/v1/warm', b'')
                self.warming = True
        except OSError:
            return 'starting'
        self.ready = json.loads(health)['text_encoder']['loaded']
        return 'ready' if self.ready else 'loading'

    def tail(self):
        lines = Path(self.log).read_text(encoding='utf-8', errors='replace').strip().splitlines()
        return '\n'.join(lines[-6:])

    def stop(self):
        self.process.terminate()
        self.process.wait()


class Local:
    """Starts services from a directory motion/setup_mac.py made, for one motion model at a time."""

    def __init__(self, data, encoder, port):
        self.data, self.port = Path(data).resolve(), port
        self.models = self.data / 'models'
        self.encoder = Path(encoder).resolve() if encoder else None
        self.python = self.data / 'venv/bin/python3'
        self.services, self.lock = {}, threading.Lock()
        self.scratch = tempfile.TemporaryDirectory(prefix='multilingual-kimodo-')
        self.token = secrets.token_urlsafe(24)
        self.token_file = Path(self.scratch.name) / 'token'
        self.token_file.touch(0o600)
        self.token_file.write_text(self.token)

    def latest(self):
        """The folder of the multilingual encoder, None without one."""
        whole = [d for d in ([self.encoder] if self.encoder else sorted(self.models.glob(ENCODERS))) if all((d / f).exists() for f in ENCODER_FILES)]
        return whole[-1] if whole else None

    def installed(self):
        program = self.python.exists()
        packages = {m: any(self.data.glob(f'venv/lib/python3*/site-packages/{m}')) for m in MODELS}
        return {'models': {m: program and packages[m] and (self.models / folder / weights).exists() for m, (folder, weights) in MODELS.items()},
                'encoders': {'multilingual': self.latest() is not None,
                             'translating': all((self.models / f).exists() for f in TRANSLATING_FILES)}}

    def status(self):
        with self.lock:
            services = {'/'.join(key): {'state': s.state(), 'error': s.error} for key, s in self.services.items()}
        return {'mode': 'local', 'supported': sys.platform == 'darwin' and os.uname().machine == 'arm64', **self.installed(), 'services': services}

    def start(self, model, encoder):
        has = self.installed()
        if not has['models'].get(model) or not has['encoders'].get(encoder):
            raise LookupError(f'{model} with {encoder} is not installed')
        with self.lock:
            for key in [k for k, s in self.services.items() if k[0] != model or k == (model, encoder) and s.state() == 'failed']:
                self.services.pop(key).stop()
            if (model, encoder) in self.services:
                return
            if self.services:  # the fixed port is taken by the other encoder
                with socket.socket() as s:
                    s.bind(('127.0.0.1', 0))
                    port = s.getsockname()[1]
            else:
                port = self.port
            text = ('--text-encoder', 'multilingual', '--text-model', self.latest()) if encoder == 'multilingual' else \
                ('--text-encoder', 'adapter', '--text-model', self.models / 'Qwen3-Embedding-0.6B',
                 '--text-projection', self.models / 'kimodo-qwen3-0.6b-adapter/adapter.safetensors', '--translate-model', self.models / 'Qwen3.5-2B-8bit')
            command = [self.python, '-I', '-B', HERE / 'motion/server.py', '--backend', model, '--device', 'mps', '--token-file', self.token_file,
                       '--port', port, '--text-idle-s', 0, *text, *OPTIONS[model]]
            env = {**os.environ, 'CHECKPOINTS_DIR': str(self.models), 'CHECKPOINT_DIR': str(self.models), 'HF_HUB_OFFLINE': '1', 'PYTORCH_ENABLE_MPS_FALLBACK': '1'}
            self.services[model, encoder] = Service(list(map(str, command)), env, port, self.token, Path(self.scratch.name) / f'{model}-{encoder}.log')

    def target(self, model, encoder):
        """(url, token) of a ready service."""
        with self.lock:
            service = self.services.get((model, encoder))
            if service is None or service.state() != 'ready':
                raise LookupError(f'{model} with {encoder} is not ready')
            return service.url, service.token

    def close(self):
        for service in self.services.values():
            service.stop()
        self.scratch.cleanup()


class Connected:
    """One motion service somebody else runs."""

    def __init__(self, url, token):
        self.url, self.token, self.warming = url.rstrip('/'), token, False

    def status(self):
        out = {'mode': 'connected', 'supported': True, 'models': dict.fromkeys(MODELS, False), 'encoders': {'multilingual': False, 'translating': False}, 'services': {}}
        try:
            code, _, body = call(self.url, self.token, '/v1/health')
        except OSError as e:
            return {**out, 'error': f'{self.url}: {e}'}
        if code != 200:
            return {**out, 'error': f'{self.url}: {json.loads(body)["error"]}'}
        health = json.loads(body)
        model = 'kimodo' if health['model'].startswith('Kimodo') else 'ardy'
        text = health.get('text_encoder', {})
        encoder = 'multilingual' if text.get('kind') == 'multilingual' else 'translating'
        out['models'][model] = out['encoders'][encoder] = True
        return {**out, 'services': {f'{model}/{encoder}': {'state': 'ready' if text.get('loaded', True) else 'loading', 'error': None}}}

    def start(self, model, encoder):
        if not self.warming:  # the first sentence would wait for the text encoder for longer than the service allows
            call(self.url, self.token, '/v1/warm', b'')
            self.warming = True

    def target(self, model, encoder):
        return self.url, self.token

    def close(self):
        pass


def serve(services, port):
    """A bound server of the page over services."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, body, content_type='application/json', headers=()):
            self.send_response(status)
            for name, value in (('Content-Type', content_type), ('Content-Length', str(len(body))), ('Cache-Control', 'no-store'), *headers):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, value):
            self._send(status, json.dumps(value).encode())

        def _local(self):
            """Whether the request names this computer: a page elsewhere may point its own name at 127.0.0.1."""
            if urlsplit('//' + self.headers.get('Host', '')).hostname in ('127.0.0.1', 'localhost'):
                return True
            self._json(403, {'error': 'open this page as http://127.0.0.1'})
            return False

        def do_GET(self):
            if not self._local():
                return
            path = urlsplit(self.path).path
            if path == '/api/status':
                return self._json(200, services.status())
            file = (WEB / (path.lstrip('/') or 'index.html')).resolve()
            if not file.is_relative_to(WEB) or not file.is_file():
                return self._json(404, {'error': 'not found'})
            self._send(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or 'application/octet-stream')

        def do_POST(self):
            # A page of another site cannot send this content type without asking first, which is never answered.
            if not self._local():
                return
            if self.headers.get('Content-Type') != 'application/json':
                return self._json(415, {'error': 'send application/json'})
            length = int(self.headers.get('Content-Length', 0))
            if length > MAX_BODY:
                return self._json(413, {'error': 'body too large'})
            try:
                body = json.loads(self.rfile.read(length))
                model, encoder = body.pop('model'), body.pop('encoder')
            except (ValueError, KeyError, TypeError, AttributeError):
                return self._json(400, {'error': 'model and encoder are needed'})
            path = urlsplit(self.path).path
            try:
                if path == '/api/start':
                    services.start(model, encoder)
                    self._json(202, {})
                elif path == '/api/generate':
                    self._forward('/v1/generate', services.target(model, encoder), json.dumps(body).encode())
                else:
                    self._json(404, {'error': 'not found'})
            except LookupError as e:
                self._json(409, {'error': str(e)})

        def _forward(self, path, target, body):
            try:
                status, headers, reply = call(*target, path, body, 60.0)
            except OSError as e:
                return self._json(502, {'error': f'the motion service does not answer: {e}'})
            self._send(status, reply, headers['Content-Type'], [(k, v) for k, v in headers.items() if k.startswith('X-')])

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', default=HERE / 'runtime')
    p.add_argument('--encoder')
    p.add_argument('--connect', metavar='URL')
    p.add_argument('--token-file')
    p.add_argument('--port', type=int, default=48931)
    p.add_argument('--service-port', type=int, default=48932)
    p.add_argument('--no-browser', action='store_true')
    args = p.parse_args()
    if args.connect and not args.token_file:
        p.error('--connect needs --token-file')
    services = Connected(args.connect, Path(args.token_file).read_text(encoding='utf-8').strip()) if args.connect else Local(args.data, args.encoder, args.service_port)
    atexit.register(services.close)
    for name in ('SIGTERM', 'SIGHUP'):  # a stop request and a closed terminal window; Windows has no SIGHUP
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: sys.exit(0))
    server = serve(services, args.port)
    url = f'http://127.0.0.1:{args.port}'
    print(f'{url}  (Ctrl-C stops it)', flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
