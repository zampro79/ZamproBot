import tempfile
import json
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from main import AppConfig, LlamaCppGui
from native_runtime import NativeRuntime
from system_resources import parse_nvidia_memory, system_memory


class ResourceTests(unittest.TestCase):
    def test_linux_memory_uses_available_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'meminfo'
            path.write_text('MemTotal: 1000 kB\nMemFree: 1 kB\nMemAvailable: 300 kB\n', encoding='ascii')
            self.assertEqual(system_memory(path), (700 * 1024, 1000 * 1024))

    def test_unavailable_or_malformed_memory(self):
        self.assertIsNone(system_memory(Path('/nonexistent/meminfo')))
        self.assertIsNone(parse_nvidia_memory('N/A, N/A'))
        self.assertEqual(parse_nvidia_memory('512, 8192\n100, 2048'), (512, 8192))

    def test_model_state_tracks_loaded_configuration(self):
        runtime = NativeRuntime()
        config = AppConfig(model='/tmp/model.gguf')
        self.assertEqual(runtime.model_state(config, 'auto'), 'unloaded')
        runtime._process = types.SimpleNamespace(poll=lambda: None)
        self.assertEqual(runtime.model_state(config, 'auto'), 'loading')
        runtime._signature = runtime.model_signature(config, 'auto')
        self.assertEqual(runtime.model_state(config, 'auto'), 'ready')
        self.assertEqual(runtime.model_state(config, 0), 'different')
        runtime._process = types.SimpleNamespace(poll=lambda: 1)
        self.assertEqual(runtime.model_state(config, 'auto'), 'unloaded')

    def test_loading_phase_is_visible_before_server_process_starts(self):
        window = LlamaCppGui.__new__(LlamaCppGui)
        labels = []
        window.stop_requested_by_user = False
        window.status = types.SimpleNamespace(showMessage=lambda _text: None)
        window.model_state_label = types.SimpleNamespace(setText=labels.append)
        window._handle_generation_phase('Loading model…')
        self.assertEqual(labels, ['Model: loading…'])

    def test_chat_token_count_uses_template_then_tokenizer(self):
        calls = []
        class Connection:
            def __init__(self, _path): pass
            def request(self, method, endpoint, body, _headers):
                self.endpoint = endpoint
                calls.append((method, endpoint, json.loads(body)))
            def getresponse(self):
                result = {'prompt': '<template>test'} if self.endpoint == '/apply-template' else {'tokens': [1, 2, 3]}
                return types.SimpleNamespace(status=200, read=lambda: json.dumps(result).encode())
            def close(self): pass
        runtime = NativeRuntime()
        runtime._directory = types.SimpleNamespace(name='/tmp')
        with patch('native_runtime.UnixConnection', Connection):
            self.assertEqual(runtime.count_chat_tokens([{'role': 'user', 'content': 'test'}]), 3)
        self.assertEqual([call[1] for call in calls], ['/apply-template', '/tokenize'])
        self.assertEqual(calls[1][2]['content'], '<template>test')


if __name__ == '__main__':
    unittest.main()
