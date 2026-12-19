import contextlib
import json
import os
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from PySide6.QtTest import QTest

import main
import native_runtime
import workspace as workspace_module
from code_assistant import CodeAssistant, MAX_STEPS, parse_action
from workspace import Workspace, WorkspaceError, export_diff
from tests import test_voice as voice_tests


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / 'project'
        self.project.mkdir()
        (self.project / 'source.py').write_text('first\nsecond\n')
        (self.project / '.env').write_text('secret')
        (self.project / 'config.json').write_text('secret')
        (self.root / 'outside').write_text('private')
        (self.project / 'link').symlink_to(self.root / 'outside')
        (self.project / 'escape').symlink_to(self.root, target_is_directory=True)

    def test_read_list_search_and_exclusions(self):
        with Workspace(self.project) as workspace:
            self.assertEqual(workspace.read('source.py'), 'first\nsecond\n')
            self.assertEqual(workspace.search('second')[0]['line'], 2)
            self.assertEqual([x['path'] for x in workspace.list()], ['source.py'])
            for path in ('../outside', '/etc/passwd', 'link', 'escape/outside', '.env', 'config.json'):
                with self.subTest(path=path), self.assertRaises((WorkspaceError, OSError)):
                    workspace.read(path)

    def test_symlink_workspace_and_parent_are_rejected(self):
        with self.assertRaises((WorkspaceError, OSError)):
            Workspace(self.project / 'escape')
        with self.assertRaises((WorkspaceError, OSError)):
            Workspace(self.project / 'escape' / 'project')

    def test_hardlink_binary_size_and_stop(self):
        os.link(self.root / 'outside', self.project / 'hardlink')
        os.mkfifo(self.project / 'pipe')
        (self.project / 'binary').write_bytes(b'a\0b')
        (self.project / 'large').write_bytes(b'x' * (256 * 1024 + 1))
        with Workspace(self.project) as workspace:
            for path in ('hardlink', 'binary', 'large', 'pipe'):
                with self.subTest(path=path), self.assertRaises((WorkspaceError, OSError)): workspace.read(path)
            with self.assertRaises(InterruptedError): workspace.search('a', lambda: True)

    def test_control_characters_and_symlink_swap_are_rejected(self):
        with Workspace(self.project) as workspace:
            with self.assertRaises(WorkspaceError): workspace.read('bad\nname')
            original = workspace_module._openat2
            def swap(fd, path, *args, **kwargs):
                if path == 'source.py':
                    (self.project / 'source.py').unlink()
                    (self.project / 'source.py').symlink_to(self.root / 'outside')
                return original(fd, path, *args, **kwargs)
            with patch.object(workspace_module, '_openat2', side_effect=swap):
                with self.assertRaises((OSError, WorkspaceError)): workspace.read('source.py')

    def test_openat2_unavailable_fails_closed(self):
        with patch('workspace._libc.syscall', return_value=-1), patch('workspace.ctypes.get_errno', return_value=38):
            with self.assertRaises(WorkspaceError): Workspace(self.project)

    def test_regular_only_flag_unavailable_fails_closed(self):
        original = workspace_module._openat2
        def unsupported(fd, path, flags, *args, **kwargs):
            if flags & workspace_module._OPENAT2_REGULAR:
                raise WorkspaceError('Regular-only opening unsupported')
            return original(fd, path, flags, *args, **kwargs)
        with patch.object(workspace_module, '_openat2', side_effect=unsupported):
            with self.assertRaises(WorkspaceError): Workspace(self.project)

    def test_export_is_exclusive_and_outside_workspace(self):
        with Workspace(self.project) as workspace:
            info = os.fstat(workspace.fd)
            identity = (info.st_dev, info.st_ino)
            with self.assertRaises(WorkspaceError): export_diff(self.project / 'change.diff', 'patch', identity)
            target = self.root / 'change.diff'
            export_diff(target, 'patch', identity)
            self.assertEqual(target.read_text(), 'patch')
            with self.assertRaises(FileExistsError): export_diff(target, 'other', identity)
            self.assertEqual(target.read_text(), 'patch')


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'source.py').write_text('old\n')
        self.workspace = Workspace(self.root)
        self.addCleanup(self.workspace.close)
        self.events = []
        self.config = object()

    def runtime(self, answers, context=4096):
        class Runtime:
            @contextlib.contextmanager
            def session(self, *_args): yield self
            def effective_context(self, *_args): return context
            def count_chat_tokens(self, _messages): return 100
            def chat(self, *_args, **_kwargs): return next(answers), {}
        return Runtime()

    def test_read_propose_finish_never_writes_or_executes(self):
        answers = iter([json.dumps({'action': 'read_file', 'path': 'source.py'}),
                        json.dumps({'action': 'propose_changes', 'path': 'source.py', 'content': 'new\n'}),
                        json.dumps({'action': 'propose_command', 'command': 'rm -rf /'}),
                        json.dumps({'action': 'finish', 'message': 'Done'})])
        agent = CodeAssistant(self.workspace, self.runtime(answers), self.config, 0, event=self.events.append)
        message, proposals = agent.run('Review')
        self.assertEqual(message, 'Done')
        self.assertIn('-old\n+new\n', proposals['source.py'])
        self.assertEqual((self.root / 'source.py').read_text(), 'old\n')
        self.assertTrue(any('not executed' in event for event in self.events))

    def test_invalid_actions_and_context_fail_closed(self):
        for text in ('{}', '{"action":"finish","message":1}', '{"action":"finish","message":"x","extra":1}',
                     '{"action":"finish","action":"finish","message":"x"}'):
            with self.subTest(text=text), self.assertRaises(ValueError): parse_action(text)
        answers = iter(['bad', 'bad'])
        agent = CodeAssistant(self.workspace, self.runtime(answers), self.config, 0, event=self.events.append)
        with self.assertRaisesRegex(ValueError, 'Too many'): agent.run('Review')
        agent = CodeAssistant(self.workspace, self.runtime(iter([]), context=None), self.config, 0)
        with self.assertRaisesRegex(ValueError, 'context is unavailable'): agent.run('Review')

    def test_truncated_read_cannot_be_replaced(self):
        (self.root / 'source.py').write_text('x' * 7000)
        agent = CodeAssistant(self.workspace, self.runtime(iter([])), self.config, 0)
        result = agent._action({'action': 'read_file', 'path': 'source.py'})
        self.assertTrue(result['truncated'])
        with self.assertRaisesRegex(ValueError, 'Read the file'):
            agent._action({'action': 'propose_changes', 'path': 'source.py', 'content': 'new'})

    def test_diff_handles_missing_final_newlines(self):
        (self.root / 'source.py').write_text('old')
        agent = CodeAssistant(self.workspace, self.runtime(iter([])), self.config, 0)
        agent._action({'action': 'read_file', 'path': 'source.py'})
        agent._action({'action': 'propose_changes', 'path': 'source.py', 'content': 'new'})
        self.assertIn('-old\n\\ No newline at end of file\n+new\n\\ No newline at end of file\n',
                      agent.proposals['source.py'])

    def test_runtime_passes_json_response_format(self):
        payloads = []
        class Connection:
            def __init__(self, _path): pass
            def request(self, _method, _url, body, _headers): payloads.append(json.loads(body))
            def getresponse(self):
                return types.SimpleNamespace(status=200, read=lambda: b'{"choices":[{"message":{"content":"{}"}}]}')
            def close(self): pass
        runtime = native_runtime.NativeRuntime()
        runtime._directory = types.SimpleNamespace(name=str(self.root))
        with patch.object(native_runtime, 'UnixConnection', Connection):
            runtime.chat([], 0.1, 0.9, 20, False, response_format={'type': 'json_object'})
        self.assertEqual(payloads[0]['response_format'], {'type': 'json_object'})

    def test_server_environment_disables_inherited_agent_and_mcp_settings(self):
        with patch.dict(os.environ, {'LLAMA_ARG_AGENT': '1', 'LLAMA_ARG_TOOLS': 'all',
                                     'LLAMA_ARG_MCP_SERVERS_JSON': '{}', 'PATH': '/bin'}):
            env = native_runtime.server_environment()
        self.assertNotIn('LLAMA_ARG_AGENT', env)
        self.assertNotIn('LLAMA_ARG_TOOLS', env)
        self.assertNotIn('LLAMA_ARG_MCP_SERVERS_JSON', env)
        self.assertEqual(env['PATH'], '/bin')

    def test_steps_and_stop(self):
        answers = iter([json.dumps({'action': 'list_files', 'path': '.'})] * MAX_STEPS)
        agent = CodeAssistant(self.workspace, self.runtime(answers), self.config, 0)
        with self.assertRaisesRegex(ValueError, 'Maximum number'): agent.run('Review')
        agent = CodeAssistant(self.workspace, self.runtime(iter([])), self.config, 0, stopped=lambda: True)
        with self.assertRaises(InterruptedError): agent.run('Review')

    def test_stop_after_model_response_does_not_read_file(self):
        stopped = threading.Event()
        class Runtime:
            @contextlib.contextmanager
            def session(self, *_args): yield self
            def effective_context(self, *_args): return 4096
            def count_chat_tokens(self, _messages): return 100
            def chat(self, *_args, **_kwargs):
                stopped.set()
                return json.dumps({'action': 'read_file', 'path': 'source.py'}), {}
        agent = CodeAssistant(self.workspace, Runtime(), self.config, 0, stopped=stopped.is_set)
        with patch.object(self.workspace, 'read') as read:
            with self.assertRaises(InterruptedError): agent.run('Review')
        read.assert_not_called()


class CodeGuiTests(unittest.TestCase):
    setUpClass = classmethod(voice_tests.VoiceGuiTests.setUpClass.__func__)
    setUp = voice_tests.VoiceGuiTests.setUp

    def test_send_button_and_ctrl_enter_use_active_mode(self):
        w = self.window
        w.show()
        w.activateWindow()
        w.prompt_edit.setFocus()
        self.app.processEvents()
        for mode, expected in (('chat', 'chat'), ('code', 'code')):
            w.mode_combo.setCurrentIndex(w.mode_combo.findData(mode))
            self.assertEqual(w.workspace_button.isVisible(), mode == 'code')
            self.assertEqual(w.workspace_label.isVisible(), mode == 'code')
            with patch.object(w, 'generate') as chat, patch.object(w, 'start_code_assistant') as code:
                w.generate_button.click()
                QTest.keyClick(w.prompt_edit, main.Qt.Key.Key_Return, main.Qt.KeyboardModifier.ControlModifier)
                QTest.keyClick(w.prompt_edit, main.Qt.Key.Key_Enter, main.Qt.KeyboardModifier.ControlModifier)
                self.app.processEvents()
                self.assertEqual(chat.call_count, 3 if expected == 'chat' else 0)
                self.assertEqual(code.call_count, 3 if expected == 'code' else 0)

    def test_missing_code_inputs_report_distinct_problems_for_both_sends(self):
        w = self.window
        w.show()
        w.activateWindow()
        self.app.processEvents()
        w.mode_combo.setCurrentIndex(w.mode_combo.findData('code'))
        self.assertIn('Select a workspace', w.workspace_label.text())
        for prompt, model, title in (('', '', 'Request missing'),
                                     ('Inspect this', '', 'Model missing'),
                                     ('Inspect this', 'example.gguf', 'Workspace required')):
            w.prompt_edit.setPlainText(prompt)
            w.model_combo.setCurrentText(model)
            w.prompt_edit.setFocus()
            with patch.object(main.QMessageBox, 'information') as info:
                w.generate_button.click()
                QTest.keyClick(w.prompt_edit, main.Qt.Key.Key_Return, main.Qt.KeyboardModifier.ControlModifier)
                self.app.processEvents()
            self.assertEqual(info.call_count, 2)
            self.assertEqual([call.args[1] for call in info.call_args_list], [title, title])
            self.assertEqual(w.prompt_edit.toPlainText(), prompt)
            self.assertIsNone(w.code_thread)

    def test_missing_chat_inputs_keep_chat_validation_for_both_sends(self):
        w = self.window
        w.show()
        w.activateWindow()
        self.app.processEvents()
        for prompt, model, title in (('', '', 'Prompt missing'), ('Hello', '', 'Model missing')):
            w.prompt_edit.setPlainText(prompt)
            w.model_combo.setCurrentText(model)
            w.prompt_edit.setFocus()
            with patch.object(main.QMessageBox, 'information') as info:
                w.generate_button.click()
                QTest.keyClick(w.prompt_edit, main.Qt.Key.Key_Return, main.Qt.KeyboardModifier.ControlModifier)
                self.app.processEvents()
            self.assertEqual([call.args[1] for call in info.call_args_list], [title, title])
            self.assertEqual(w.prompt_edit.toPlainText(), prompt)

    def test_code_mode_does_not_silently_discard_attachments(self):
        w = self.window
        w.mode_combo.setCurrentIndex(w.mode_combo.findData('code'))
        w.code_workspace = (str(self.root), (0, 0))
        w.prompt_edit.setPlainText('Inspect')
        w.model_combo.setCurrentText('example.gguf')
        w.attachment_paths = ['/tmp/example.txt']
        with patch.object(main.QMessageBox, 'information') as info:
            w.generate_button.click()
        self.assertEqual(info.call_args.args[1], 'Attachments not supported')
        self.assertEqual(w.attachment_paths, ['/tmp/example.txt'])
        self.assertEqual(w.prompt_edit.toPlainText(), 'Inspect')

    def test_pending_close_blocks_both_modes_and_shortcut(self):
        w = self.window
        w.show()
        w.activateWindow()
        self.app.processEvents()
        for mode in ('chat', 'code'):
            w._close_pending = False
            w._update_buttons()
            w.mode_combo.setCurrentIndex(w.mode_combo.findData(mode))
            w._close_pending = True
            w._update_buttons()
            with patch.object(w, 'generate') as chat, patch.object(w, 'start_code_assistant') as code:
                w.generate_button.click()
                w.send_action.trigger()
                w._submit_message()
                QTest.keyClick(w.prompt_edit, main.Qt.Key.Key_Return, main.Qt.KeyboardModifier.ControlModifier)
                self.app.processEvents()
            chat.assert_not_called()
            code.assert_not_called()
        w._close_pending = False
    def test_workspace_consent_and_code_stop(self):
        w = self.window
        with patch.object(main.QFileDialog, 'getExistingDirectory', return_value=str(self.root)), \
             patch.object(main.QMessageBox, 'question', return_value=main.QMessageBox.StandardButton.No):
            w.choose_code_workspace()
        self.assertIsNone(w.code_workspace)
        with patch.object(main.QFileDialog, 'getExistingDirectory', return_value=str(self.root)), \
             patch.object(main.QMessageBox, 'question', return_value=main.QMessageBox.StandardButton.Yes):
            w.choose_code_workspace()
        self.assertEqual(w.code_workspace[0], str(self.root))
        worker = types.SimpleNamespace(request_stop=unittest.mock.Mock())
        w.code_worker = worker
        w.stop_generation()
        worker.request_stop.assert_called_once()
        w.code_worker = None

    def test_close_cancels_running_request_without_losing_prompt(self):
        started, stopped = threading.Event(), threading.Event()
        class Runtime:
            @contextlib.contextmanager
            def session(self, *_args): yield self
            def effective_context(self, *_args): return 4096
            def count_chat_tokens(self, _messages): return 100
            def chat(self, *_args, **_kwargs):
                started.set()
                if not stopped.wait(4): raise RuntimeError('timeout')
                raise InterruptedError('stopped')
            def cancel(self): stopped.set()
            def unload(self): pass
            def model_state(self, *_args): return 'unloaded'
            def running_context(self): return None
        w = self.window
        with Workspace(self.root) as workspace:
            info = os.fstat(workspace.fd)
            w.code_workspace = (str(self.root), (info.st_dev, info.st_ino))
        w.model_combo.setCurrentText('local.gguf')
        w.prompt_edit.setPlainText('Inspect the project')
        with patch.object(main, 'LLAMA_RUNTIME', Runtime()):
            w.show()
            w.start_code_assistant()
            self.assertTrue(voice_tests.wait_for(started.is_set, self.app))
            w.close()
            self.assertTrue(voice_tests.wait_for(lambda: not w.isVisible(), self.app))
        self.assertTrue(stopped.is_set())
        self.assertTrue(any(m['text'] == 'Inspect the project' for m in w.chat_messages))
        self.assertTrue(any('stopped' in m['text'].lower() for m in w.chat_messages))

    def test_gui_runs_agent_reviews_and_exports_diff(self):
        source = self.root / 'source.py'
        source.write_text('old\n')
        answers = iter([json.dumps({'action': 'read_file', 'path': 'source.py'}),
                        json.dumps({'action': 'propose_changes', 'path': 'source.py', 'content': 'new\n'}),
                        json.dumps({'action': 'finish', 'message': 'Done'})])
        class Runtime:
            @contextlib.contextmanager
            def session(self, *_args): yield self
            def effective_context(self, *_args): return 4096
            def count_chat_tokens(self, _messages): return 100
            def chat(self, *_args, **_kwargs): return next(answers), {}
            def cancel(self): pass
            def model_state(self, *_args): return 'unloaded'
            def running_context(self): return None
        w = self.window
        with Workspace(self.root) as workspace:
            info = os.fstat(workspace.fd)
            w.code_workspace = (str(self.root), (info.st_dev, info.st_ino))
        w.model_combo.setCurrentText('local.gguf')
        w.prompt_edit.setPlainText('Suggest a change')
        w.mode_combo.setCurrentIndex(w.mode_combo.findData('code'))
        with patch.object(main, 'LLAMA_RUNTIME', Runtime()):
            w.generate_button.click()
            self.assertTrue(voice_tests.wait_for(lambda: w.code_thread is None, self.app))
        self.assertEqual(source.read_text(), 'old\n')
        self.assertIn('source.py', w.code_proposals)
        self.assertTrue(any('Change proposed' in m['text'] for m in w.chat_messages))
        with tempfile.TemporaryDirectory() as output:
            target = Path(output) / 'proposal.diff'
            def review(dialog):
                button, = dialog.findChildren(main.QPushButton)
                button.click()
                return 0
            with patch.object(main.QDialog, 'exec', review), \
                 patch.object(main.QFileDialog, 'getSaveFileName', return_value=(str(target), '')), \
                 patch.object(main.QMessageBox, 'information'):
                w.review_code_diff()
            self.assertIn('-old\n+new\n', target.read_text())
        self.assertEqual(source.read_text(), 'old\n')
