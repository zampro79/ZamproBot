import contextlib
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import documents
import main
from native_runtime import NativeRuntime


def wait_until(predicate, timeout=4, pump=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pump:
            pump()
        if predicate():
            return True
        time.sleep(0.01)
    return False


class CancellationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.QApplication.instance() or main.QApplication([])

    def test_video_stop_terminates_running_process_and_removes_frames(self):
        entered = threading.Event()
        stopped = threading.Event()
        processes, temp_paths, errors = [], [], []
        real_popen = subprocess.Popen
        def start(command, **kwargs):
            temp_paths.append(Path(command[-1]).parent)
            process = real_popen([sys.executable, '-c', 'import time; time.sleep(30)'], **kwargs)
            processes.append(process)
            entered.set()
            return process
        def work():
            try:
                documents.video_content(Path('/unused.mp4'), stopped.is_set)
            except BaseException as exc:
                errors.append(exc)
        with patch.object(documents, 'media_info', return_value=(8, False)), \
             patch.object(documents.subprocess, 'Popen', side_effect=start):
            thread = threading.Thread(target=work)
            thread.start()
            self.assertTrue(entered.wait(3))
            stopped.set()
            thread.join(4)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(errors[0], InterruptedError)
        self.assertIsNotNone(processes[0].poll())
        self.assertFalse(temp_paths[0].exists())

    def test_title_stop_interrupts_server_request_and_emits_cancelled(self):
        started = threading.Event()
        interrupted = threading.Event()
        class Runtime:
            @contextlib.contextmanager
            def session(self, *_args):
                yield self
            def chat(self, _messages, **kwargs):
                started.set()
                if not interrupted.wait(3):
                    raise RuntimeError('timeout in test')
                raise ConnectionError('server stopped')
            def cancel(self):
                interrupted.set()
        worker = main.TitleWorker('id', main.AppConfig(model='model'), 'domanda', 'risposta')
        cancelled, failed = [], []
        worker.cancelled.connect(lambda: cancelled.append(True))
        worker.failed.connect(lambda *_args: failed.append(True))
        with patch.object(main, 'LLAMA_RUNTIME', Runtime()):
            thread = threading.Thread(target=worker.run)
            thread.start()
            self.assertTrue(started.wait(3))
            worker.request_stop()
            thread.join(4)
        self.assertFalse(thread.is_alive())
        self.assertTrue(wait_until(lambda: bool(cancelled), pump=self.app.processEvents))
        self.assertEqual(cancelled, [True])
        self.assertEqual(failed, [])

    def test_cancelled_session_does_not_start_server(self):
        runtime = NativeRuntime()
        with patch.object(runtime, 'start') as start:
            with self.assertRaises(InterruptedError):
                with runtime.session(main.AppConfig(), 'auto', lambda: True):
                    pass
        start.assert_not_called()

    def test_cancel_unblocks_request_if_server_ignores_termination(self):
        script = ("import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                  "print('ready', flush=True); time.sleep(30)")
        process = subprocess.Popen([sys.executable, '-u', '-c', script],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        runtime = NativeRuntime()
        runtime._process = process
        runtime._directory = types.SimpleNamespace(name='/tmp')
        entered, errors = threading.Event(), []
        class BlockingConnection:
            def __init__(self, _path): pass
            def request(self, *_args, **_kwargs): pass
            def getresponse(self):
                entered.set()
                process.stdout.read(1)
                raise ConnectionError('server stopped')
            def close(self): pass
        def request():
            try:
                runtime.chat([], 0.7, 0.9, 10, False)
            except Exception as exc:
                errors.append(exc)
        try:
            self.assertEqual(process.stdout.readline(), b'ready\n')
            with patch('native_runtime.UnixConnection', BlockingConnection):
                thread = threading.Thread(target=request)
                thread.start()
                self.assertTrue(entered.wait(2))
                runtime.cancel()
                thread.join(6)
            self.assertFalse(thread.is_alive())
            self.assertIsNotNone(process.poll())
            self.assertTrue(errors)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()


class GuiLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.QApplication.instance() or main.QApplication([])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        for item in (patch.object(main, 'CONFIG_PATH', root / 'config.json'),
                     patch.object(main, 'CHAT_STORE_PATH', root / 'chats.json'),
                     patch.object(main.LlamaCppGui, '_start_resource_monitor'),
                     patch.object(main.LlamaCppGui, 'load_system_prompts'),
                     patch.object(main.LlamaCppGui, 'refresh_models'),
                     patch.object(main.QMessageBox, 'warning'),
                     patch.object(main.QMessageBox, 'critical')):
            self.stack.enter_context(item)
        self.window = main.LlamaCppGui()
        self.window._resource_timer = types.SimpleNamespace(stop=lambda: None)
        self.window._gpu_timeout = types.SimpleNamespace(stop=lambda: None)
        self.window._gpu_process = types.SimpleNamespace(state=lambda: main.QProcess.ProcessState.NotRunning)
        self.addCleanup(self.window.deleteLater)

    def test_stream_chunks_batch_and_flush_before_error(self):
        w = self.window
        w.chat_messages = [{'sender': 'Tu', 'text': 'domanda'}, {'sender': 'llama.cpp', 'text': ''}]
        w.pending_user_prompt = 'domanda'
        w.pending_user_message_index, w.pending_assistant_message_index = 0, 1
        rendered = []
        w.render_chat = lambda: rendered.append(w.chat_messages[-1]['text'])
        w._append_to_last_message('uno')
        w._append_to_last_message(' due')
        self.assertEqual(rendered, [])
        w._handle_error('errore')
        self.assertIn('uno due', w.chat_messages[-1]['text'])
        self.assertIn('Incomplete response', w.chat_messages[-1]['text'])
        self.assertTrue(rendered)
        chat = w._current_conversation()
        self.assertIn('uno due', chat['messages'][-1]['text'])

    def test_unload_runs_in_worker_and_does_not_block_gui(self):
        w = self.window
        started, release = threading.Event(), threading.Event()
        def unload():
            started.set()
            release.wait(5)
        with patch.object(main.LLAMA_RUNTIME, 'unload', side_effect=unload):
            w._unload_current_model(main.AppConfig(), True)
            self.assertTrue(started.wait(2))
            self.assertTrue(w.is_unloading)
            ticks = []
            main.QTimer.singleShot(0, lambda: ticks.append(True))
            self.assertTrue(wait_until(lambda: bool(ticks), pump=self.app.processEvents))
            self.assertFalse(w.generate_button.isEnabled())
            release.set()
            self.assertTrue(wait_until(lambda: not w.is_unloading, pump=self.app.processEvents))

    def test_title_uses_generation_configuration(self):
        w = self.window
        original = main.AppConfig(model='original.gguf', unload_after_generate=False)
        w.generate_worker = types.SimpleNamespace(config=original)
        w.pending_user_prompt = 'domanda'
        w.pending_history_prompt = 'domanda'
        w.chat_messages = [{'sender': 'Tu', 'text': 'domanda'}, {'sender': 'llama.cpp', 'text': 'risposta'}]
        w.model_combo.setCurrentText('different.gguf')
        captured = []
        w._start_title_generation = lambda config: captured.append(config) or False
        w._handle_generation_done()
        self.assertIs(captured[0], original)
        self.assertEqual(captured[0].model, 'original.gguf')

    def test_close_cancels_title_and_waits_for_async_unload(self):
        w = self.window
        started, cancel, unloading, release = (threading.Event() for _ in range(4))
        @contextlib.contextmanager
        def session(*_args):
            yield types.SimpleNamespace(chat=chat)
        def chat(_messages, **_kwargs):
            started.set()
            if not cancel.wait(4):
                raise RuntimeError('timeout in test')
            raise ConnectionError('cancelled')
        def unload():
            unloading.set()
            release.wait(5)
        w.pending_user_prompt = 'domanda'
        w.chat_messages = [{'sender': 'Tu', 'text': 'domanda'}, {'sender': 'llama.cpp', 'text': 'risposta'}]
        w.show()
        self.app.processEvents()
        try:
            with patch.object(main.LLAMA_RUNTIME, 'session', side_effect=session), \
                 patch.object(main.LLAMA_RUNTIME, 'cancel', side_effect=cancel.set), \
                 patch.object(main.LLAMA_RUNTIME, 'unload', side_effect=unload):
                self.assertTrue(w._start_title_generation(main.AppConfig(model='model')))
                self.assertTrue(started.wait(2))
                w.close()
                self.assertTrue(w._close_pending)
                self.assertTrue(cancel.is_set())
                self.assertTrue(wait_until(unloading.is_set, pump=self.app.processEvents))
                self.assertTrue(w.isVisible())
                ticks = []
                main.QTimer.singleShot(0, lambda: ticks.append(True))
                self.assertTrue(wait_until(lambda: bool(ticks), pump=self.app.processEvents))
                release.set()
                self.assertTrue(wait_until(lambda: not w.isVisible(), pump=self.app.processEvents))
        finally:
            cancel.set()
            release.set()
            wait_until(lambda: not w.is_generating_title and not w.is_unloading, pump=self.app.processEvents)

    def test_close_stops_video_extraction_and_cleans_temp_directory(self):
        w = self.window
        started = threading.Event()
        processes, temp_paths = [], []
        real_popen = subprocess.Popen
        def start(command, **kwargs):
            temp_paths.append(Path(command[-1]).parent)
            process = real_popen([sys.executable, '-c', 'import time; time.sleep(30)'], **kwargs)
            processes.append(process)
            started.set()
            return process
        root = Path(self.directory.name)
        model, projector, video = root / 'model.gguf', root / 'mmproj.gguf', root / 'video.mp4'
        for path in (model, projector, video):
            path.touch()
        w.model_combo.setCurrentText(str(model))
        w.mmproj_edit.setText(str(projector))
        w.prompt_edit.setPlainText('Descrivi')
        w.attachment_paths = [str(video)]
        w.show()
        self.app.processEvents()
        try:
            with patch.object(documents, 'media_info', return_value=(8, False)), \
                 patch.object(documents.subprocess, 'Popen', side_effect=start), \
                 patch.object(main.LLAMA_RUNTIME, 'unload'), \
                 patch.object(main.QMessageBox, 'question', return_value=main.QMessageBox.StandardButton.Yes):
                w.generate()
                self.assertTrue(started.wait(3))
                w.close()
                self.assertTrue(w._close_pending)
                self.assertTrue(wait_until(lambda: not w.isVisible(), timeout=6, pump=self.app.processEvents))
            self.assertIsNotNone(processes[0].poll())
            self.assertFalse(temp_paths[0].exists())
        finally:
            if processes and processes[0].poll() is None:
                processes[0].kill()
                processes[0].wait()
            wait_until(lambda: not w.is_generating and not w.is_unloading, pump=self.app.processEvents)

    def test_stop_flushes_and_persists_partial_stream(self):
        w = self.window
        w.chat_messages = [{'sender': 'Tu', 'text': 'domanda'}, {'sender': 'llama.cpp', 'text': ''}]
        w.pending_user_prompt = 'domanda'
        w.pending_history_prompt = 'domanda'
        w.pending_user_message_index, w.pending_assistant_message_index = 0, 1
        w.stop_requested_by_user = True
        rendered = []
        w.render_chat = lambda: rendered.append(w.chat_messages[-1]['text'])
        w._append_to_last_message('parziale')
        self.assertEqual(rendered, [])
        w._handle_generation_done()
        self.assertIn('parziale', rendered)
        chat = w._current_conversation()
        self.assertEqual(chat['messages'][-1]['text'], 'parziale')
        self.assertEqual(chat['history'][-1]['content'], 'parziale')

    def test_stop_button_interrupts_video_extraction_and_keeps_gui_open(self):
        w = self.window
        started = threading.Event()
        processes, temp_paths = [], []
        real_popen = subprocess.Popen
        def start(command, **kwargs):
            temp_paths.append(Path(command[-1]).parent)
            process = real_popen([sys.executable, '-c', 'import time; time.sleep(30)'], **kwargs)
            processes.append(process)
            started.set()
            return process
        root = Path(self.directory.name)
        model, projector, video = root / 'model.gguf', root / 'mmproj.gguf', root / 'video.mp4'
        for path in (model, projector, video):
            path.touch()
        w.model_combo.setCurrentText(str(model))
        w.mmproj_edit.setText(str(projector))
        w.prompt_edit.setPlainText('Descrivi')
        w.attachment_paths = [str(video)]
        w.show()
        self.app.processEvents()
        try:
            with patch.object(documents, 'media_info', return_value=(8, False)), \
                 patch.object(documents.subprocess, 'Popen', side_effect=start), \
                 patch.object(main.LLAMA_RUNTIME, 'cancel'):
                w.generate()
                self.assertTrue(started.wait(3))
                w.stop_generation()
                self.assertTrue(wait_until(lambda: not w.is_generating, pump=self.app.processEvents))
            self.assertTrue(w.isVisible())
            self.assertIsNotNone(processes[0].poll())
            self.assertFalse(temp_paths[0].exists())
        finally:
            if processes and processes[0].poll() is None:
                processes[0].kill()
                processes[0].wait()
            w.hide()

    def test_stop_before_response_restores_and_saves_prompt_and_attachments(self):
        w = self.window
        w.chat_messages = [{'sender': 'Tu', 'text': 'originale'}, {'sender': 'llama.cpp', 'text': ''}]
        w.pending_user_prompt = 'originale'
        w.pending_history_prompt = 'originale'
        w.pending_user_message_index, w.pending_assistant_message_index = 0, 1
        w.prompt_edit.setPlainText('bozza successiva')
        w.attachment_paths = ['/tmp/allegato uno.txt', '/tmp/immagine.png']
        w.stop_requested_by_user = True
        w._handle_generation_done()
        self.assertEqual(w.prompt_edit.toPlainText(), 'originale\n\nbozza successiva')
        self.assertEqual(w.attachment_paths, ['/tmp/allegato uno.txt', '/tmp/immagine.png'])
        stored = __import__('json').loads((Path(self.directory.name) / 'chats.json').read_text())
        message = stored['conversations'][0]['messages'][-1]
        self.assertEqual(message['sender'], 'Bozza interrotta')
        for value in ('originale', 'bozza successiva', '/tmp/allegato uno.txt', '/tmp/immagine.png'):
            self.assertIn(value, message['text'])

    def test_close_before_response_leaves_recoverable_saved_draft(self):
        w = self.window
        started, stopped = threading.Event(), threading.Event()
        root = Path(self.directory.name)
        model, document = root / 'model.gguf', root / 'allegato.txt'
        model.touch()
        document.write_text('data')
        def prepare(_paths, stop, _phase):
            started.set()
            while not stop():
                time.sleep(0.01)
            stopped.set()
            raise InterruptedError('stop')
        w.model_combo.setCurrentText(str(model))
        w.prompt_edit.setPlainText('messaggio conservato')
        w.attachment_paths = [str(document)]
        w.show()
        self.app.processEvents()
        with patch.object(main, 'prepare_attachments', side_effect=prepare), \
             patch.object(main.LLAMA_RUNTIME, 'cancel'), \
             patch.object(main.LLAMA_RUNTIME, 'unload'), \
             patch.object(main.QMessageBox, 'question', return_value=main.QMessageBox.StandardButton.Yes):
            try:
                w.generate()
                self.assertTrue(started.wait(2))
                w.close()
                self.assertTrue(wait_until(lambda: not w.isVisible(), timeout=6, pump=self.app.processEvents))
                self.assertTrue(stopped.is_set())
            finally:
                if w.generate_worker is not None:
                    w.generate_worker.stop_requested = True
                wait_until(lambda: not w.is_generating and not w.is_unloading, pump=self.app.processEvents)
        stored = __import__('json').loads((root / 'chats.json').read_text())
        message = stored['conversations'][0]['messages'][-1]
        self.assertEqual(message['sender'], 'Bozza interrotta')
        self.assertIn('messaggio conservato', message['text'])
        self.assertIn(str(document), message['text'])

    def test_close_pending_disables_action_and_guards_direct_generation(self):
        w = self.window
        w._close_pending = True
        w.prompt_edit.setPlainText('nuovo')
        w.model_combo.setCurrentText('/tmp/model.gguf')
        w._update_buttons()
        self.assertFalse(w.send_action.isEnabled())
        with patch.object(main, 'GenerateWorker') as worker:
            w.send_action.trigger()
            w.generate()
        worker.assert_not_called()
        self.assertFalse(w.is_generating)

    def test_close_during_ffprobe_terminates_process_and_keeps_draft(self):
        w = self.window
        entered = threading.Event()
        processes = []
        real_popen = subprocess.Popen
        def start(command, **kwargs):
            self.assertEqual(command[0], 'ffprobe')
            process = real_popen([sys.executable, '-c', 'import time; time.sleep(30)'], **kwargs)
            processes.append(process)
            entered.set()
            return process
        root = Path(self.directory.name)
        model, projector, video = root / 'model.gguf', root / 'mmproj.gguf', root / 'video.mp4'
        for path in (model, projector, video):
            path.touch()
        w.model_combo.setCurrentText(str(model))
        w.mmproj_edit.setText(str(projector))
        w.prompt_edit.setPlainText('Descrivi ffprobe')
        w.attachment_paths = [str(video)]
        w.show()
        self.app.processEvents()
        try:
            with patch.object(documents.subprocess, 'Popen', side_effect=start),                  patch.object(main.LLAMA_RUNTIME, 'cancel'),                  patch.object(main.LLAMA_RUNTIME, 'unload'),                  patch.object(main.QMessageBox, 'question', return_value=main.QMessageBox.StandardButton.Yes):
                w.generate()
                self.assertTrue(entered.wait(2))
                w.close()
                self.assertTrue(wait_until(lambda: not w.isVisible(), timeout=6, pump=self.app.processEvents))
            self.assertIsNotNone(processes[0].poll())
            stored = __import__('json').loads((root / 'chats.json').read_text())
            text = stored['conversations'][0]['messages'][-1]['text']
            self.assertIn('Descrivi ffprobe', text)
            self.assertIn(str(video), text)
        finally:
            if processes and processes[0].poll() is None:
                processes[0].kill()
                processes[0].wait()
            wait_until(lambda: not w.is_generating and not w.is_unloading, pump=self.app.processEvents)


class MoreCancellationTests(unittest.TestCase):
    def test_ffprobe_is_terminated_when_stopped(self):
        entered, stopped = threading.Event(), threading.Event()
        processes, errors = [], []
        real_popen = subprocess.Popen
        def start(_command, **kwargs):
            process = real_popen([sys.executable, '-c', 'import time; time.sleep(30)'], **kwargs)
            processes.append(process)
            entered.set()
            return process
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'video.mp4'
            path.touch()
            def run():
                try:
                    documents.media_info(path, stopped.is_set)
                except BaseException as exc:
                    errors.append(exc)
            with patch.object(documents.subprocess, 'Popen', side_effect=start):
                thread = threading.Thread(target=run)
                thread.start()
                self.assertTrue(entered.wait(2))
                stopped.set()
                thread.join(4)
            self.assertFalse(thread.is_alive())
            self.assertIsInstance(errors[0], InterruptedError)
            self.assertIsNotNone(processes[0].poll())

    def test_stop_after_probe_does_not_start_transcription(self):
        stopped = threading.Event()
        def probe(_path, _stopped):
            stopped.set()
            return 5, True
        with patch.object(documents, 'media_info', side_effect=probe) as info, \
             patch.object(documents, 'transcribe_media') as transcribe:
            with self.assertRaises(InterruptedError):
                documents.video_content(Path('/unused'), stopped.is_set)
        info.assert_called_once()
        transcribe.assert_not_called()

    def test_video_reuses_probe_metadata_for_audio(self):
        def frame(command, _stopped):
            Path(command[-1]).write_bytes(b'image')
        with patch.object(documents, 'media_info', return_value=(8, True)) as info, \
             patch.object(documents, 'transcribe_media', return_value='voce') as transcribe, \
             patch.object(documents, 'extract_video_frame', side_effect=frame):
            transcript, images = documents.video_content(Path('/unused'))
        info.assert_called_once()
        self.assertEqual(transcribe.call_args.kwargs['metadata'], (8, True))
        self.assertEqual(transcript, 'voce')
        self.assertEqual(len(images), 4)

    def test_server_start_failure_closes_temp_resources(self):
        runtime = NativeRuntime()
        directories, logs = [], []
        real_dir, real_file = tempfile.TemporaryDirectory, tempfile.TemporaryFile
        def make_dir(*args, **kwargs):
            item = real_dir(*args, **kwargs)
            directories.append(Path(item.name))
            return item
        def make_file(*args, **kwargs):
            item = real_file(*args, **kwargs)
            logs.append(item)
            return item
        with patch('native_runtime.tempfile.TemporaryDirectory', side_effect=make_dir), \
             patch('native_runtime.tempfile.TemporaryFile', side_effect=make_file), \
             patch('native_runtime.server_binary', side_effect=RuntimeError('assente')):
            with self.assertRaisesRegex(RuntimeError, 'assente'):
                runtime.start(main.AppConfig(model='model'), 'auto')
        self.assertFalse(directories[0].exists())
        self.assertTrue(logs[0].closed)
        self.assertIsNone(runtime._directory)
        self.assertIsNone(runtime._log)

    def test_stream_stop_keeps_event_already_received_once(self):
        state, parts = {'stopped': False}, []
        class Response:
            status = 200
            def __iter__(self):
                state['stopped'] = True
                yield b'data: {"choices":[{"delta":{"content":"ultimo"}}]}\n'
                yield b'data: {"choices":[{"delta":{"content":"oltre"}}]}\n'
        class Connection:
            def __init__(self, _path): pass
            def request(self, *args, **kwargs): pass
            def getresponse(self): return Response()
            def close(self): pass
        runtime = NativeRuntime()
        runtime._directory = types.SimpleNamespace(name='/tmp')
        with patch('native_runtime.UnixConnection', Connection):
            text, _ = runtime.chat([], .7, .9, 10, True, on_chunk=parts.append,
                                   stopped=lambda: state['stopped'])
        self.assertEqual(text, 'ultimo')
        self.assertEqual(parts, ['ultimo'])

    def test_non_stream_stop_keeps_completed_response_once(self):
        state, parts = {'stopped': False}, []
        class Response:
            status = 200
            def read(self):
                state['stopped'] = True
                return b'{"choices":[{"message":{"content":"completo"}}]}'
        class Connection:
            def __init__(self, _path): pass
            def request(self, *args, **kwargs): pass
            def getresponse(self): return Response()
            def close(self): pass
        runtime = NativeRuntime()
        runtime._directory = types.SimpleNamespace(name='/tmp')
        with patch('native_runtime.UnixConnection', Connection):
            text, _ = runtime.chat([], .7, .9, 10, False, on_chunk=parts.append,
                                   stopped=lambda: state['stopped'])
        self.assertEqual(text, 'completo')
        self.assertEqual(parts, ['completo'])
