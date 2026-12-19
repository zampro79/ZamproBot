import contextlib
import json
import struct
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import main
from native_runtime import NativeRuntime, gguf_context_length


def gguf_string(value):
    data = value.encode('utf-8')
    return struct.pack('<Q', len(data)) + data


def gguf(entries):
    return b'GGUF' + struct.pack('<IQQ', 3, 0, len(entries)) + b''.join(entries)


class MetadataTests(unittest.TestCase):
    def test_missing_and_truncated_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.gguf'
            path.write_bytes(gguf([]))
            self.assertEqual(gguf_context_length(str(path)), 0)
            path.write_bytes(gguf([gguf_string('broken') + struct.pack('<IQ', 8, 999)]))
            with self.assertRaisesRegex(ValueError, 'Truncated'):
                gguf_context_length(str(path))

    def test_architecture_selects_own_context_and_missing_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.gguf'
            wrong = gguf_string('other.context_length') + struct.pack('<II', 4, 99999)
            arch = gguf_string('general.architecture') + struct.pack('<I', 8) + gguf_string('qwen')
            right = gguf_string('qwen.context_length') + struct.pack('<II', 4, 32768)
            path.write_bytes(gguf([wrong, arch, right]))
            self.assertEqual(gguf_context_length(str(path)), 32768)
            path.write_bytes(gguf([wrong, arch]))
            self.assertEqual(gguf_context_length(str(path)), 0)

    def test_worker_reports_missing_without_using_configured_value(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.gguf'
            path.write_bytes(gguf([]))
            worker = main.ModelContextWorker(main.AppConfig(model=str(path), num_ctx=4096))
            results = []
            worker.finished.connect(lambda *args: results.append(args))
            worker.run()
            self.assertEqual(results, [(0, 'GGUF metadata')])

    def test_worker_reports_unreadable_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.gguf'
            path.write_bytes(b'GGUF')
            worker = main.ModelContextWorker(main.AppConfig(model=str(path), num_ctx=4096))
            errors = []
            worker.failed.connect(errors.append)
            worker.run()
            self.assertIn('Truncated', errors[0])


class ServerContextTests(unittest.TestCase):
    def test_props_context_and_unavailable(self):
        class Connection:
            result = {'default_generation_settings': {'n_ctx': 2048}}
            def __init__(self, _path, timeout=2): pass
            def request(self, *_args): pass
            def getresponse(self):
                return types.SimpleNamespace(status=200, read=lambda: json.dumps(self.result).encode())
            def close(self): pass
        with patch('native_runtime.UnixConnection', Connection):
            self.assertEqual(NativeRuntime._read_effective_context('/tmp/x'), 2048)
            Connection.result = {'default_generation_settings': {'n_ctx': '2048'}}
            self.assertIsNone(NativeRuntime._read_effective_context('/tmp/x'))

    def test_non_streaming_finish_reason_is_preserved(self):
        class Connection:
            def __init__(self, _path): pass
            def request(self, *_args, **_kwargs): pass
            def getresponse(self):
                body = {'choices': [{'finish_reason': 'length', 'message': {'content': 'parte'}}], 'usage': {}}
                return types.SimpleNamespace(status=200, read=lambda: json.dumps(body).encode())
            def close(self): pass
        runtime = NativeRuntime()
        runtime._directory = types.SimpleNamespace(name='/tmp')
        with patch('native_runtime.UnixConnection', Connection):
            text, usage = runtime.chat([], .7, .9, 4, False)
        self.assertEqual(text, 'parte')
        self.assertEqual(usage['finish_reason'], 'length')

    def test_streaming_finish_reason_is_preserved(self):
        class Response:
            status = 200
            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":null}]}\n'
                yield b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n'
                yield b'data: [DONE]\n'
        class Connection:
            def __init__(self, _path): pass
            def request(self, *_args, **_kwargs): pass
            def getresponse(self): return Response()
            def close(self): pass
        runtime = NativeRuntime()
        runtime._directory = types.SimpleNamespace(name='/tmp')
        with patch('native_runtime.UnixConnection', Connection):
            text, usage = runtime.chat([], .7, .9, 4, True)
        self.assertEqual((text, usage['finish_reason']), ('ok', 'length'))

    def test_title_rejects_length_finish_and_keeps_existing_title(self):
        class Runtime:
            def chat(self, _messages, **kwargs):
                self.limit = kwargs['max_tokens']
                return 'Titolo tronc', {'finish_reason': 'length'}
        runtime = Runtime()
        @contextlib.contextmanager
        def session(*_args):
            yield runtime
        worker = main.TitleWorker('id', main.AppConfig(model='m'), 'domanda', 'risposta')
        results, errors = [], []
        worker.finished.connect(lambda *args: results.append(args))
        worker.failed.connect(lambda *args: errors.append(args))
        with patch.object(main.LLAMA_RUNTIME, 'session', side_effect=session):
            worker.run()
        self.assertEqual(results, [])
        self.assertIn('limit', errors[0][1])
        self.assertEqual(runtime.limit, 64)

    def test_long_title_is_cut_at_word_boundary(self):
        title = main.clean_chat_title('parola ' * 8 + 'abcdefghijklmnopqrstuvwxyz')
        self.assertFalse(title.endswith(' '))
        self.assertEqual(title, 'parola parola parola parola parola parola')
        title = main.clean_chat_title('lunghissima' * 8 + ' parola')
        self.assertEqual(title, 'lunghissima' * 8)


class ContextUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.QApplication.instance() or main.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        for item in (patch.object(main, 'CONFIG_PATH', root / 'config.json'),
                     patch.object(main, 'CHAT_STORE_PATH', root / 'chats.json'),
                     patch.object(main.LlamaCppGui, '_start_resource_monitor'),
                     patch.object(main.LlamaCppGui, 'load_system_prompts'),
                     patch.object(main.LlamaCppGui, 'refresh_models'),
                     patch.object(main.QMessageBox, 'warning')):
            self.stack.enter_context(item)
        self.window = main.LlamaCppGui()
        self.addCleanup(self.window.deleteLater)

    def test_separate_declared_requested_and_effective_context(self):
        w = self.window
        w.model_combo.setCurrentText('/model.gguf')
        w.num_ctx_spin.setValue(2048)
        w.context_worker = types.SimpleNamespace(config=main.AppConfig(model='/model.gguf'))
        with patch.object(main.LLAMA_RUNTIME, 'effective_context', return_value=1536):
            w._handle_context_window(32768, 'metadati')
        label = w.num_ctx_source_label.text()
        self.assertIn('GGUF declared: 32768', label)
        self.assertIn('requested: 2048', label)
        self.assertIn('actual: 1536', label)
        self.assertEqual(w.num_ctx_spin.value(), 2048)
        w.context_worker = None

    def test_existing_server_context_is_identified_as_previous_configuration(self):
        w = self.window
        w.model_combo.setCurrentText('/model.gguf')
        w.num_ctx_spin.setValue(4096)
        with patch.object(main.LLAMA_RUNTIME, 'effective_context', return_value=None), \
             patch.object(main.LLAMA_RUNTIME, 'running_context', return_value=2048):
            w._update_context_display()
        text = w.num_ctx_source_label.text()
        self.assertIn('requested: 4096', text)
        self.assertIn('actual: 2048 (server with different settings)', text)

    def test_missing_metadata_and_configured_context_remain_editable(self):
        w = self.window
        w.model_combo.setCurrentText('/model.gguf')
        w.context_worker = types.SimpleNamespace(config=main.AppConfig(model='/model.gguf'))
        w._handle_context_window(0, 'metadati')
        self.assertIn('GGUF declared: unavailable', w.num_ctx_source_label.text())
        w.num_ctx_spin.setValue(8192)
        self.assertEqual(w.num_ctx_spin.value(), 8192)
        w._handle_context_error('errore metadati')
        self.assertIn('GGUF declared: unavailable', w.num_ctx_source_label.text())
        w.context_worker = None

    def test_stale_model_context_is_ignored(self):
        w = self.window
        w.model_combo.setCurrentText('/nuovo.gguf')
        w.context_worker = types.SimpleNamespace(config=main.AppConfig(model='/vecchio.gguf'))
        w._handle_context_window(99999, 'metadati')
        self.assertNotIn('99999', w.num_ctx_source_label.text())
        w.context_worker = None

    def test_model_change_during_metadata_read_schedules_new_read(self):
        w = self.window
        w.model_combo.setCurrentText('/nuovo.gguf')
        w._context_timer.stop()
        worker = types.SimpleNamespace(config=main.AppConfig(model='/vecchio.gguf'))
        thread = object()
        w.context_worker, w.context_thread = worker, thread
        w.is_loading_context = True
        w._finish_context_refresh(thread, worker)
        self.assertTrue(w._context_timer.isActive())
        self.assertTrue(w._context_refresh_needed)
        w._context_timer.stop()

    def test_count_warns_against_actual_context_not_requested(self):
        w = self.window
        w.num_ctx_spin.setValue(4096)
        w.num_predict_spin.setValue(512)
        w._token_count_key = lambda: ('key',)
        w._handle_token_count_done({'count': 700, 'visual': 0, 'prepared': [],
                                    'fingerprint': (), 'key': ('key',), 'server_context': 1024})
        text = w.token_preview_label.text()
        self.assertIn('700 / 1024', text)
        self.assertIn('remaining space: 324', text)
        self.assertIn('may not fit', text)

    def test_unknown_server_context_does_not_claim_residual(self):
        w = self.window
        w._token_count_key = lambda: ('key',)
        w._handle_token_count_done({'count': 700, 'visual': 0, 'prepared': [],
                                    'fingerprint': (), 'key': ('key',), 'server_context': None})
        self.assertIn('remaining space not calculated', w.token_preview_label.text())
