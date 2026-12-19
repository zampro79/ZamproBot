"""Local llama-server access through a private Unix socket."""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float = 600):
        super().__init__('localhost', timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def server_binary() -> str:
    binary = shutil.which('llama-server')
    if not binary:
        raise RuntimeError('llama-server not found in PATH. Install llama.cpp with llama-server.')
    return binary


def server_environment():
    """Do not enable experimental agent tools or MCP through inherited settings."""
    env = os.environ.copy()
    for key in ('LLAMA_ARG_AGENT', 'LLAMA_ARG_TOOLS', 'LLAMA_ARG_TOOLS_RUNTIME',
                'LLAMA_ARG_MCP_SERVERS_CONFIG', 'LLAMA_ARG_MCP_SERVERS_JSON',
                'LLAMA_ARG_UI_MCP_PROXY', 'LLAMA_ARG_UI_MCP_PROXY_ALLOW_PRIVATE_URLS',
                'LLAMA_ARG_ALLOW_UNAUTHENTICATED_TOOLS'):
        env.pop(key, None)
    return env


def server_command(binary, config, socket_path, layers):
    auto = layers == 'auto'
    command = [binary, '--model', config.model, '--host', socket_path, '--no-webui',
               '--no-warmup', '--fit', 'on' if auto else 'off', '--parallel', '1',
               '--ctx-size', str(config.num_ctx), '--threads', str(config.n_threads),
               '--threads-batch', str(config.n_threads), '--n-gpu-layers',
               'all' if layers == -1 else str(layers),
               '--flash-attn', 'on' if config.flash_attention else 'off',
               '--cache-type-k', config.kv_cache_type, '--cache-type-v', config.kv_cache_type,
               '--reasoning', 'on' if config.thinking else 'off', '--reasoning-format', 'none']
    if layers == 0:
        command.extend(['--no-kv-offload', '--no-op-offload'])
    if config.mmproj_path:
        command.extend(['--mmproj', str(Path(config.mmproj_path).expanduser())])
    return command


def gguf_context_length(path: str) -> int:
    """Read GGUF metadata without allocating model tensors."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, 'rb') as f:
        def read(n):
            value = f.read(n)
            if len(value) != n:
                raise ValueError('Truncated GGUF metadata')
            return value
        def u32(): return struct.unpack('<I', read(4))[0]
        def u64(): return struct.unpack('<Q', read(8))[0]
        def string():
            n = u64()
            if n > 16 * 1024 * 1024:
                raise ValueError('GGUF string too large')
            return read(n).decode('utf-8', errors='replace')
        file_size = os.fstat(f.fileno()).st_size
        def advance(n):
            if n > file_size - f.tell():
                raise ValueError('Truncated GGUF metadata')
            f.seek(n, os.SEEK_CUR)
        def skip(kind):
            if kind in sizes:
                advance(sizes[kind])
            elif kind == 8:
                advance(u64())
            elif kind == 9:
                subtype, count = u32(), u64()
                if count > 100_000_000:
                    raise ValueError('GGUF array too large')
                if subtype in sizes:
                    advance(sizes[subtype] * count)
                else:
                    for _ in range(count): skip(subtype)
            else:
                raise ValueError(f'Unknown GGUF type: {kind}')
        if read(4) != b'GGUF' or u32() not in (2, 3):
            raise ValueError('Unsupported GGUF format')
        u64()
        count = u64()
        if count > 1_000_000:
            raise ValueError('Invalid GGUF metadata count')
        architecture = None
        contexts = {}
        for _ in range(count):
            key = string()
            kind = u32()
            if key == 'general.architecture' and kind == 8:
                architecture = string()
                if f'{architecture}.context_length' in contexts:
                    return contexts[f'{architecture}.context_length']
            elif key.endswith('.context_length') and kind in (4, 10):
                contexts[key] = u32() if kind == 4 else u64()
                if architecture and key == f'{architecture}.context_length':
                    return contexts[key]
            else:
                skip(kind)
        if architecture:
            return contexts.get(f'{architecture}.context_length', 0)
        return next(iter(contexts.values())) if len(contexts) == 1 else 0


class NativeRuntime:
    def __init__(self):
        self._lock = threading.RLock()
        self._process = None
        self._signature = None
        self._directory = None
        self._log = None
        self.last_gpu_layers = None
        self._effective_context = None

    def _stop(self):
        process = self._process
        if process and process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                process.wait(timeout=3)
        self._process = None
        self._signature = None
        self.last_gpu_layers = None
        self._effective_context = None
        if self._log:
            self._log.close()
            self._log = None
        if self._directory:
            self._directory.cleanup()
            self._directory = None

    def cancel(self):
        # Può essere chiamato dal thread GUI mentre una sessione è bloccata.
        process = self._process
        if process and process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                return
            # Un server che ignora SIGTERM non deve tenere bloccata una richiesta.
            def force_stop():
                if process.poll() is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
            timer = threading.Timer(3, force_stop)
            timer.daemon = True
            timer.start()

    def unload(self):
        with self._lock:
            self._stop()

    def _error_log(self):
        if not self._log:
            return ''
        self._log.flush()
        self._log.seek(0, os.SEEK_END)
        self._log.seek(max(0, self._log.tell() - 6000))
        return self._log.read().decode('utf-8', errors='replace').strip()

    @staticmethod
    def model_signature(config, layers):
        return (str(Path(config.model).resolve()), config.num_ctx, config.n_threads,
                layers, config.flash_attention, config.kv_cache_type, config.thinking, config.mmproj_path)

    def model_state(self, config, layers):
        process = self._process
        if process is None or process.poll() is not None:
            return 'unloaded'
        if self._signature is None:
            return 'loading'
        return 'ready' if self._signature == self.model_signature(config, layers) else 'different'

    def running_context(self):
        process = self._process
        if process is None or process.poll() is not None or self._signature is None:
            return None
        return self._effective_context

    def effective_context(self, config, layers):
        if self.model_state(config, layers) != 'ready':
            return None
        return self.running_context()

    @staticmethod
    def _read_effective_context(path):
        conn = UnixConnection(path, timeout=2)
        try:
            conn.request('GET', '/props')
            response = conn.getresponse()
            body = response.read()
            if response.status != 200:
                return None
            data = json.loads(body)
            value = data.get('default_generation_settings', {}).get('n_ctx')
            return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None
        except (OSError, http.client.HTTPException, ValueError, TypeError, AttributeError):
            return None
        finally:
            conn.close()

    def start(self, config, layers, stopped=lambda: False, on_status=lambda _: None):
        if stopped():
            raise InterruptedError('Operation cancelled')
        signature = self.model_signature(config, layers)
        if self._process and self._process.poll() is None and self._signature == signature:
            return
        on_status('Loading model…')
        self._stop()
        try:
            self._directory = tempfile.TemporaryDirectory(prefix='llama-gui-')
            path = str(Path(self._directory.name) / 'server.sock')
            self._log = tempfile.TemporaryFile()
            command = server_command(server_binary(), config, path, layers)
            self._process = subprocess.Popen(command, stdout=self._log, stderr=subprocess.STDOUT,
                                             env=server_environment())
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if stopped():
                    raise InterruptedError('Generation stopped')
                if self._process.poll() is not None:
                    raise RuntimeError('llama-server exited while loading:\n' + self._error_log())
                try:
                    conn = UnixConnection(path, timeout=1)
                    try:
                        conn.request('GET', '/health')
                        response = conn.getresponse()
                        response.read()
                        if response.status == 200:
                            self._effective_context = self._read_effective_context(path)
                            self._signature = signature
                            self.last_gpu_layers = layers
                            return
                    finally:
                        conn.close()
                except (OSError, http.client.HTTPException):
                    pass
                time.sleep(0.2)
            raise TimeoutError('Model loading timed out')
        except BaseException:
            self._stop()
            raise

    @contextlib.contextmanager
    def session(self, config, layers, stopped=lambda: False, on_status=lambda _: None):
        with self._lock:
            if stopped():
                raise InterruptedError('Operation cancelled')
            self.start(config, layers, stopped, on_status)
            if stopped():
                raise InterruptedError('Operation cancelled')
            yield self

    def count_chat_tokens(self, messages):
        """Count text prompt tokens after applying the server template."""
        path = str(Path(self._directory.name) / 'server.sock')

        def post(endpoint, payload):
            conn = UnixConnection(path)
            try:
                conn.request('POST', endpoint, json.dumps(payload).encode('utf-8'),
                             {'Content-Type': 'application/json'})
                response = conn.getresponse()
                body = response.read().decode('utf-8', errors='replace')
                if response.status != 200:
                    raise RuntimeError(f'llama-server HTTP {response.status}: {body}')
                return json.loads(body)
            finally:
                conn.close()

        formatted = post('/apply-template', {'messages': messages})
        tokenized = post('/tokenize', {'content': formatted['prompt'], 'add_special': False,
                                       'parse_special': True})
        return len(tokenized['tokens'])

    def chat(self, messages, temperature, top_p, max_tokens, stream, on_chunk=lambda _: None, stopped=lambda: False, thinking=None, response_format=None):
        path = str(Path(self._directory.name) / 'server.sock')
        payload = {'messages': messages, 'temperature': temperature, 'top_p': top_p,
                   'max_tokens': max_tokens, 'stream': stream, 'timings_per_token': True}
        if thinking is not None:
            payload['chat_template_kwargs'] = {'enable_thinking': thinking}
        if response_format is not None:
            payload['response_format'] = response_format
        if stream:
            payload['stream_options'] = {'include_usage': True}
        conn = UnixConnection(path)
        text, usage, timings, finish_reason = '', {}, {}, None
        try:
            if stopped():
                raise InterruptedError('Operation cancelled')
            conn.request('POST', '/v1/chat/completions', json.dumps(payload).encode('utf-8'), {'Content-Type': 'application/json'})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f'llama-server HTTP {response.status}: {response.read().decode("utf-8", errors="replace")}')
            if stream:
                completed = False
                for raw in response:
                    # Il punto di arresto è dopo la riga già ricevuta: non
                    # perdiamo un frammento consegnato insieme allo Stop.
                    line = raw.decode('utf-8').strip()
                    if not line.startswith('data:'):
                        if stopped(): break
                        continue
                    data = line[5:].strip()
                    if data == '[DONE]':
                        completed = True
                        break
                    event = json.loads(data)
                    if event.get('error'): raise RuntimeError(str(event['error']))
                    usage = event.get('usage') or usage
                    timings = event.get('timings') or timings
                    for choice in event.get('choices') or []:
                        finish_reason = choice.get('finish_reason') or finish_reason
                        part = (choice.get('delta') or {}).get('content') or ''
                        if part:
                            text += part
                            on_chunk(part)
                    if stopped():
                        break
                if not completed and not stopped():
                    raise RuntimeError('The streaming response ended before completion.')
            else:
                result = json.loads(response.read())
                usage = result.get('usage') or {}
                timings = result.get('timings') or {}
                choice = result['choices'][0]
                finish_reason = choice.get('finish_reason')
                text = choice['message'].get('content') or ''
                if text: on_chunk(text)
            if finish_reason:
                usage = dict(usage, finish_reason=finish_reason)
            if timings:
                usage = dict(usage, timings=timings)
            return text, usage
        finally:
            conn.close()
