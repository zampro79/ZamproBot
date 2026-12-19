import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import main
from version import __version__


def wait_for(predicate, app, timeout=5):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


class VoiceGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.QApplication.instance() or main.QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.warning = self.stack.enter_context(patch.object(main.QMessageBox, 'warning'))
        for item in (patch.object(main, 'APP_DIR', self.root),
                     patch.object(main, 'CONFIG_PATH', self.root / 'config.json'),
                     patch.object(main, 'CHAT_STORE_PATH', self.root / 'chats.json'),
                     patch.object(main.LlamaCppGui, '_start_resource_monitor'),
                     patch.object(main.LlamaCppGui, 'load_system_prompts'),
                     patch.object(main.LlamaCppGui, 'refresh_models'),
                     patch.object(main.LLAMA_RUNTIME, 'unload')):
            self.stack.enter_context(item)
        self.window = main.LlamaCppGui()
        self.window._resource_timer = types.SimpleNamespace(stop=lambda: None, start=lambda: None)
        self.window._gpu_timeout = types.SimpleNamespace(stop=lambda: None)
        self.window._gpu_process = types.SimpleNamespace(state=lambda: main.QProcess.ProcessState.NotRunning)
        self.addCleanup(self.window.deleteLater)

    def helper(self, name, script):
        (self.root / name).write_text(script)

    def test_name_is_visible_without_changing_chat_identifiers(self):
        w = self.window
        self.assertEqual(w.windowTitle(), f'ZamproBot {__version__}')
        message = {'sender': 'llama.cpp', 'text': 'ciao'}
        self.assertIn('ZamproBot', w._message_html(message, 0))
        self.assertEqual(message['sender'], 'llama.cpp')

    def test_legacy_identifiers_are_displayed_in_english_and_preserved(self):
        w = self.window
        self.assertEqual(w.tts_engine_combo.currentText(), 'System')
        self.assertEqual(w.current_config().tts_engine, 'sistema')
        messages = [{'sender': 'Tu', 'text': 'existing text'},
                    {'sender': 'Immagine', 'text': 'example.png'},
                    {'sender': 'Bozza interrotta', 'text': 'draft'}]
        for message, label in zip(messages, ('You', 'Image', 'Interrupted draft')):
            self.assertIn(label, w._message_html(message, 0))
        w.chat_messages = messages
        speech = w._chat_text_for_speech()
        self.assertIn('You: existing text', speech)
        self.assertIn('Image: attached image example.png', speech)
        self.assertEqual([m['sender'] for m in messages], ['Tu', 'Immagine', 'Bozza interrotta'])

    def test_dictation_appends_without_overwriting_and_does_not_send(self):
        self.helper('dictation_process.py', '''import json,sys
print(json.dumps({'event':'recording'}),flush=True)
sys.stdin.readline()
print(json.dumps({'event':'transcribing'}),flush=True)
print(json.dumps({'event':'result','text':'testo dettato'}),flush=True)
''')
        w = self.window
        w.prompt_edit.setPlainText('testo esistente')
        w.toggle_dictation()
        self.assertTrue(wait_for(lambda: 'Recording' in w.status.currentMessage(), self.app))
        self.assertFalse(w.generate_button.isEnabled())
        temp_path = Path(w.dictation_process.audio_temp.name)
        w.toggle_dictation()
        self.assertTrue(wait_for(lambda: w.dictation_process is None, self.app))
        self.assertEqual(w.prompt_edit.toPlainText(), 'testo esistente testo dettato')
        self.assertFalse(temp_path.exists())
        self.assertFalse(w.is_generating)

    def test_cancel_during_transcription_stops_process_and_cleans_temp(self):
        self.helper('dictation_process.py', '''import json,time
print(json.dumps({'event':'transcribing'}),flush=True)
time.sleep(30)
''')
        w = self.window
        w.prompt_edit.setPlainText('non modificare')
        w.toggle_dictation()
        self.assertTrue(wait_for(lambda: 'Whisper transcription' in w.status.currentMessage(), self.app))
        process = w.dictation_process
        pid, temp_path = process.processId(), Path(process.audio_temp.name)
        w.cancel_dictation()
        self.assertTrue(wait_for(lambda: w.dictation_process is None, self.app))
        self.assertFalse(temp_path.exists())
        self.assertEqual(w.prompt_edit.toPlainText(), 'non modificare')
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        self.warning.assert_not_called()

    def test_dictation_failure_reports_error_and_restores_chat(self):
        self.helper('dictation_process.py', "import sys; print('microfono unavailable',file=sys.stderr); sys.exit(2)")
        w = self.window
        w.toggle_dictation()
        self.assertTrue(wait_for(lambda: w.dictation_process is None, self.app))
        self.assertIn('microfono unavailable', self.warning.call_args.args[2])
        self.assertTrue(w.generate_button.isEnabled())

    def test_kokoro_stop_cleans_temporary_audio_and_uses_selected_settings(self):
        self.helper('kokoro_tts.py', '''import json,sys,time,pathlib
p=json.load(sys.stdin)
pathlib.Path(p['audio_path']).write_text(json.dumps(p))
time.sleep(30)
''')
        w = self.window
        w.tts_engine_combo.setCurrentIndex(w.tts_engine_combo.findData('kokoro'))
        w.kokoro_python_edit.setText(sys.executable)
        w.kokoro_voice_combo.setCurrentText('im_nicola')
        w.kokoro_speed_spin.setValue(1.3)
        w.chat_messages = [{'sender': 'Tu', 'text': 'segreto utente'},
                           {'sender': 'llama.cpp', 'text': '<think>privato</think>Solo risposta'}]
        w.read_response_aloud()
        process = w.tts_process
        temp_path = Path(process.audio_temp.name)
        audio = temp_path / 'risposta.wav'
        self.assertTrue(wait_for(audio.exists, self.app))
        payload = json.loads(audio.read_text())
        self.assertEqual(payload['voice'], 'im_nicola')
        self.assertEqual(payload['speed'], 1.3)
        self.assertEqual(payload['text'], 'Solo risposta')
        pid = process.processId()
        w.stop_voice()
        self.assertTrue(wait_for(lambda: w.tts_process is None, self.app))
        self.assertFalse(temp_path.exists())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        self.warning.assert_not_called()

    def test_missing_kokoro_python_reports_error_and_cleans_temp(self):
        w = self.window
        w.tts_engine_combo.setCurrentIndex(w.tts_engine_combo.findData('kokoro'))
        w.kokoro_python_edit.setText(str(self.root / 'missing-python'))
        w._start_voice('ciao')
        temp_path = Path(w.tts_process.audio_temp.name)
        self.assertTrue(wait_for(lambda: w.tts_process is None, self.app))
        self.assertFalse(temp_path.exists())
        self.warning.assert_called_once()

    def test_close_cancels_active_dictation_before_exit(self):
        self.helper('dictation_process.py', '''import json,time
print(json.dumps({'event':'transcribing'}),flush=True)
time.sleep(30)
''')
        w = self.window
        w.show()
        w.toggle_dictation()
        self.assertTrue(wait_for(lambda: 'Whisper transcription' in w.status.currentMessage(), self.app))
        temp_path = Path(w.dictation_process.audio_temp.name)
        w.close()
        self.assertTrue(wait_for(lambda: not w.isVisible(), self.app))
        self.assertIsNone(w.dictation_process)
        self.assertFalse(temp_path.exists())

    def test_cancel_during_recording_cleans_process(self):
        self.helper('dictation_process.py', "import json,time; print(json.dumps({'event':'recording'}),flush=True); time.sleep(30)")
        w = self.window
        w.toggle_dictation()
        self.assertTrue(wait_for(lambda: 'Recording' in w.status.currentMessage(), self.app))
        temp_path = Path(w.dictation_process.audio_temp.name)
        w.cancel_dictation()
        self.assertTrue(wait_for(lambda: w.dictation_process is None, self.app))
        self.assertFalse(temp_path.exists())

    def test_close_cancels_kokoro_and_cleans_audio(self):
        self.helper('kokoro_tts.py', "import json,sys,time,pathlib; p=json.load(sys.stdin); pathlib.Path(p['audio_path']).touch(); time.sleep(30)")
        w = self.window
        w.tts_engine_combo.setCurrentIndex(w.tts_engine_combo.findData('kokoro'))
        w.kokoro_python_edit.setText(sys.executable)
        w.show()
        w._start_voice('ciao')
        temp_path = Path(w.tts_process.audio_temp.name)
        self.assertTrue(wait_for(lambda: (temp_path / 'risposta.wav').exists(), self.app))
        w.close()
        self.assertTrue(wait_for(lambda: not w.isVisible(), self.app))
        self.assertIsNone(w.tts_process)
        self.assertFalse(temp_path.exists())

    def test_speech_dispatcher_is_not_used_when_it_is_the_only_backend(self):
        w = self.window
        with patch.object(main.shutil, 'which', side_effect=lambda name: '/usr/bin/spd-say' if name == 'spd-say' else None), \
             patch.object(main.QProcess, 'start') as start:
            w._start_voice('ciao')
            w.stop_voice()
            self.assertIsNone(w.tts_process)
            start.assert_not_called()
        self.assertIn('Speech Dispatcher', self.warning.call_args.args[2])

    def test_cancel_discards_result_already_buffered(self):
        self.helper('dictation_process.py', "import time; time.sleep(30)")
        w = self.window
        w.prompt_edit.setPlainText('testo esistente')
        w.toggle_dictation()
        process = w.dictation_process
        self.assertTrue(wait_for(lambda: process.state() == main.QProcess.ProcessState.Running, self.app))
        process.pending_bytes = b'{"event":"result","text":"tardivo"}\n'
        w.cancel_dictation()
        w._dictation_output(process)
        self.assertTrue(wait_for(lambda: w.dictation_process is None, self.app))
        self.assertEqual(w.prompt_edit.toPlainText(), 'testo esistente')

    def test_cleanup_error_releases_process_and_allows_close(self):
        self.helper('dictation_process.py', "import time; time.sleep(30)")
        self.helper('kokoro_tts.py', "import time; time.sleep(30)")
        for voice in (False, True):
            with self.subTest(kokoro=voice):
                w = self.window
                if voice:
                    w.tts_engine_combo.setCurrentIndex(w.tts_engine_combo.findData('kokoro'))
                    w.kokoro_python_edit.setText(sys.executable)
                    w._start_voice('ciao')
                    process = w.tts_process
                else:
                    w.toggle_dictation()
                    process = w.dictation_process
                self.assertTrue(wait_for(lambda: process.state() == main.QProcess.ProcessState.Running, self.app))
                temporary = process.audio_temp
                path = temporary.name
                with patch.object(temporary, 'cleanup', side_effect=PermissionError('negato')):
                    if voice:
                        w.show()
                        w.close()
                    else:
                        w.cancel_dictation()
                    self.assertTrue(wait_for(lambda: (w.tts_process if voice else w.dictation_process) is None, self.app))
                    self.assertIn(path, self.warning.call_args.args[2])
                    if voice:
                        self.assertTrue(wait_for(lambda: not w.isVisible(), self.app))
                    else:
                        self.assertTrue(w._prepare_threads_for_close())
                temporary.cleanup()
                self.warning.reset_mock()

    def test_kokoro_speed_retains_loaded_precision_until_edited(self):
        (self.root / 'config.json').write_text(json.dumps({'kokoro_speed': 1.234567}))
        w = main.LlamaCppGui()
        self.addCleanup(w.deleteLater)
        self.assertEqual(w.kokoro_speed_spin.value(), 1.23)
        self.assertIn('1.234567', w.kokoro_speed_spin.toolTip())
        self.assertTrue(w.save_current_config(False))
        self.assertEqual(json.loads((self.root / 'config.json').read_text())['kokoro_speed'], 1.234567)
        w.kokoro_speed_spin.setValue(1.4)
        self.assertTrue(w.save_current_config(False))
        self.assertEqual(json.loads((self.root / 'config.json').read_text())['kokoro_speed'], 1.4)

    def test_voice_settings_round_trip(self):
        w = self.window
        w.whisper_model_edit.setText('/models/whisper')
        w.tts_engine_combo.setCurrentIndex(w.tts_engine_combo.findData('kokoro'))
        w.kokoro_voice_combo.setCurrentText('im_nicola')
        w.kokoro_speed_spin.setValue(1.2)
        self.assertTrue(w.save_current_config(False))
        config = main.load_config()
        self.assertEqual((config.whisper_model_path, config.tts_engine, config.kokoro_voice, config.kokoro_speed),
                         ('/models/whisper', 'kokoro', 'im_nicola', 1.2))


class DictationProcessTests(unittest.TestCase):
    def test_stop_drains_blocks_after_stream_stops_before_creating_wav(self):
        import dictation_process
        ready = threading.Event()
        class Commands:
            def __iter__(self):
                ready.wait(2)
                yield 'stop\n'
        class Stream:
            def __init__(self, callback, **kwargs):
                self.callback = callback
            def __enter__(self):
                self.callback(b'\x01\x00' * 1600, 1600, None, False)
                ready.set()
                time.sleep(.2)
                return self
            def __exit__(self, *args):
                self.callback(b'\x02\x00' * 800, 800, None, False)
        sounddevice = types.SimpleNamespace(RawInputStream=Stream, query_devices=lambda **kwargs: {'default_samplerate': 16000})
        class Model:
            def __init__(self, *args, **kwargs): pass
            def transcribe(self, path, **kwargs):
                with wave.open(path, 'rb') as audio:
                    assert audio.getnframes() == 2400
                    assert audio.readframes(2400) == b'\x01\x00' * 1600 + b'\x02\x00' * 800
                return [types.SimpleNamespace(text='ciao')], None
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(sys.modules, {'sounddevice': sounddevice, 'faster_whisper': types.SimpleNamespace(WhisperModel=Model)}), \
             patch.object(sys, 'stdin', Commands()), patch('builtins.print') as output:
            dictation_process.run('small', str(Path(directory) / 'audio.wav'))
        self.assertEqual(json.loads(output.call_args.args[0]), {'event': 'result', 'text': 'ciao'})

    def test_microphone_and_whisper_offline_flow_with_simulated_modules(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'sounddevice.py').write_text('''import threading,time

def query_devices(kind): return {'default_samplerate': 16000}
class RawInputStream:
    def __init__(self, callback, **kwargs): self.callback=callback; self.running=False
    def __enter__(self):
        self.running=True
        def produce():
            while self.running:
                self.callback(b'\\x00\\x00'*1600, 1600, None, False)
                time.sleep(.02)
        threading.Thread(target=produce,daemon=True).start()
        return self
    def __exit__(self,*args): self.running=False
''')
            (root / 'faster_whisper.py').write_text('''import os
class WhisperModel:
    def __init__(self, model, **kwargs):
        assert model == 'small' and kwargs['local_files_only'] is True
        assert os.environ.get('HF_HUB_OFFLINE') == '1'
    def transcribe(self,path,**kwargs):
        assert os.path.getsize(path)>44 and kwargs['language']=='it'
        return [type('S',(),{'text':' ciao '})(),type('S',(),{'text':' mondo '})()], None
''')
            target = Path(__file__).resolve().parent.parent / 'dictation_process.py'
            env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE='1')
            process = subprocess.Popen([sys.executable, str(target), 'small', str(root / 'audio.wav')],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       text=True, env=env)
            try:
                first = process.stdout.readline()
                self.assertEqual(json.loads(first)['event'], 'recording')
                time.sleep(.15)
                process.stdin.write('stop\n')
                process.stdin.flush()
                output, error = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 0, error)
                events = [json.loads(line) for line in output.splitlines()]
                self.assertEqual(events[-1], {'event': 'result', 'text': 'ciao mondo'})
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()

    def test_missing_sounddevice_reports_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'sounddevice.py').write_text("raise ImportError('not installed')\n")
            env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE='1')
            result = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / 'dictation_process.py'),
                                     'small', str(root / 'audio.wav')],
                                    input='', capture_output=True, text=True, env=env, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('requirements-voice.txt', result.stderr)

    def test_missing_portaudio_reports_system_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'sounddevice.py').write_text("raise OSError('PortAudio library not found')\n")
            env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE='1')
            result = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / 'dictation_process.py'),
                                     'small', str(root / 'audio.wav')],
                                    input='', capture_output=True, text=True, env=env, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('PortAudio', result.stderr)

    def test_missing_whisper_reports_common_requirements(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'sounddevice.py').write_text('')
            (root / 'faster_whisper.py').write_text("raise ImportError('not installed')\n")
            env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE='1')
            result = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / 'dictation_process.py'),
                                     'small', str(root / 'audio.wav')],
                                    input='', capture_output=True, text=True, env=env, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('requirements.txt', result.stderr)
