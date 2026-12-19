import json
import multiprocessing
import tempfile
import threading
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import main
from persistence import SaveConflict, SnapshotFile


def process_save(path, barrier, results, value):
    snapshot = SnapshotFile(Path(path))
    snapshot.read()
    barrier.wait(timeout=5)
    try:
        snapshot.write({'value': value}, main.atomic_write_json)
        results.put(('saved', value))
    except SaveConflict:
        results.put(('conflict', value))


class SnapshotTests(unittest.TestCase):
    def test_simultaneous_writers_leave_one_winner(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.json'
            path.write_text('{"initial": true}')
            first, second = SnapshotFile(path), SnapshotFile(path)
            first.read()
            second.read()
            barrier = threading.Barrier(2)
            outcomes = []

            def save(snapshot, value):
                barrier.wait()
                try:
                    snapshot.write({'value': value}, main.atomic_write_json)
                    outcomes.append(('saved', value))
                except SaveConflict:
                    outcomes.append(('conflict', value))

            threads = [threading.Thread(target=save, args=(first, 1)),
                       threading.Thread(target=save, args=(second, 2))]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(5)
                self.assertFalse(thread.is_alive())
            self.assertEqual(sorted(kind for kind, _ in outcomes), ['conflict', 'saved'])
            self.assertEqual(json.loads(path.read_text())['value'],
                             next(value for kind, value in outcomes if kind == 'saved'))

    def test_two_processes_cannot_silently_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text('{}')
            context = multiprocessing.get_context('spawn')
            barrier, results = context.Barrier(2), context.Queue()
            processes = [context.Process(target=process_save, args=(str(path), barrier, results, value))
                         for value in (1, 2)]
            for process in processes:
                process.start()
            for process in processes:
                process.join(10)
                if process.is_alive():
                    process.terminate()
                    process.join()
                    self.fail('Writer process did not finish')
                self.assertEqual(process.exitcode, 0)
            outcomes = [results.get(timeout=2), results.get(timeout=2)]
            self.assertEqual(sorted(kind for kind, _ in outcomes), ['conflict', 'saved'])
            self.assertEqual(json.loads(path.read_text())['value'],
                             next(value for kind, value in outcomes if kind == 'saved'))

    def test_export_after_both_writes_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'chats.json'
            export = Path(directory) / 'export.json'
            snapshot = SnapshotFile(path)
            snapshot.read()
            window = types.SimpleNamespace(_recovery_cache={})
            with patch.object(main, 'atomic_write_json', side_effect=OSError('no')), \
                    patch.object(main.QMessageBox, 'critical'), \
                    patch.object(main.QMessageBox, 'warning'), \
                    patch.object(main.QFileDialog, 'getSaveFileName', return_value=(str(export), '')):
                self.assertTrue(main.LlamaCppGui._persist(window, snapshot, {'data': 'ok'}, 'Chat'))
            self.assertEqual(json.loads(export.read_text()), {'data': 'ok'})
            with self.assertRaises(FileExistsError):
                main.write_new_json(export, {'different': True})
            self.assertEqual(json.loads(export.read_text()), {'data': 'ok'})

    def test_creation_deletion_and_failed_read_are_conflicts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.json'
            snapshot = SnapshotFile(path)
            self.assertIsNone(snapshot.read())
            path.write_text('{}')
            with self.assertRaises(SaveConflict):
                snapshot.write({'new': 1}, main.atomic_write_json)
            snapshot.read()
            path.unlink()
            with self.assertRaises(SaveConflict):
                snapshot.write({'new': 1}, main.atomic_write_json)
            unloaded = SnapshotFile(path)
            with patch.object(unloaded, '_read', side_effect=PermissionError('no')):
                with self.assertRaises(PermissionError):
                    unloaded.read()
            with self.assertRaises(SaveConflict):
                unloaded.write({}, main.atomic_write_json)

    def test_conflict_saves_recovery_and_warns_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'chats.json'
            path.write_text('{"original": 1}')
            snapshot = SnapshotFile(path)
            snapshot.read()
            path.write_text('{"other": 2}')
            window = types.SimpleNamespace(_recovery_cache={})
            with patch.object(main.QMessageBox, 'warning') as warning:
                self.assertTrue(main.LlamaCppGui._persist(window, snapshot, {'mine': 3}, 'Chat'))
            self.assertEqual(json.loads(path.read_text()), {'other': 2})
            recovery, = Path(directory).glob('chats.json.recovery-*.json')
            self.assertEqual(json.loads(recovery.read_text()), {'mine': 3})
            self.assertIn(str(recovery), warning.call_args.args[2])

    def test_write_and_recovery_failure_keeps_state_for_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            snapshot = SnapshotFile(path)
            snapshot.read()
            window = types.SimpleNamespace(_recovery_cache={})
            payload = {'mine': 'preserved'}
            with patch.object(main, 'atomic_write_json', side_effect=PermissionError('no')), \
                    patch.object(main.QMessageBox, 'critical') as critical, \
                    patch.object(main.QFileDialog, 'getSaveFileName', return_value=('', '')):
                self.assertFalse(main.LlamaCppGui._persist(window, snapshot, payload, 'Config'))
                critical.assert_called_once()
            self.assertEqual(payload, {'mine': 'preserved'})
            with patch.object(main.QMessageBox, 'warning'):
                self.assertTrue(main.LlamaCppGui._persist(window, snapshot, payload, 'Config'))
            self.assertEqual(json.loads(path.read_text()), payload)


class MalformedDataTests(unittest.TestCase):
    def test_bad_elements_are_backed_up_before_valid_ones_are_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'chats.json'
            data = {'conversations': [{'messages': [{'sender': 'Tu', 'text': 'ok'}, 42],
                                       'history': [{'role': 'user', 'content': 'ok'},
                                                   {'role': [], 'content': 'bad'}]}]}
            original = json.dumps(data).encode()
            path.write_bytes(original)
            with patch.object(main, 'CHAT_STORE_PATH', path):
                store = main.load_chat_store()
            self.assertEqual(len(store['conversations'][0]['messages']), 1)
            self.assertEqual(len(store['conversations'][0]['history']), 1)
            backup, = Path(directory).glob('chats.json.invalid-*.bak')
            self.assertEqual(backup.read_bytes(), original)
            self.assertIn(str(backup), store['warning'])

    def test_failed_partial_backup_keeps_valid_data_and_blocks_saves(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'chats.json'
            original = b'{"conversations":[{"messages":[{"sender":"Tu","text":"ok"},1]}]}'
            path.write_bytes(original)
            with patch.object(main, 'CHAT_STORE_PATH', path), \
                    patch.object(main.os, 'open', side_effect=PermissionError('no')):
                store = main.load_chat_store()
            self.assertTrue(store['read_only'])
            self.assertEqual(store['conversations'][0]['messages'][0]['text'], 'ok')
            self.assertEqual(path.read_bytes(), original)

    def test_invalid_config_encoding_is_reported_in_strict_mode(self):
        with self.assertRaises(UnicodeDecodeError):
            main.load_config(b'\xff', strict=True)
        self.assertEqual(main.load_config(b'\xff'), main.AppConfig())

    def test_invalid_chat_encoding_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'chats.json'
            path.write_bytes(b'\xff')
            with patch.object(main, 'CHAT_STORE_PATH', path):
                store = main.load_chat_store()
            backup, = Path(directory).glob('chats.json.invalid-*.bak')
            self.assertEqual(backup.read_bytes(), b'\xff')
            self.assertIn(str(backup), store['warning'])


class RecoveryRegressionTests(unittest.TestCase):
    def test_altered_recovery_cannot_allow_close_when_rewrite_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'chats.json'
            path.write_text('{"old":1}')
            snapshot = SnapshotFile(path)
            snapshot.read()
            path.write_text('{"other":2}')
            state = types.SimpleNamespace(_recovery_cache={}, _needs_reconciliation=set())
            with patch.object(main.QMessageBox, 'warning'):
                self.assertTrue(main.LlamaCppGui._persist(state, snapshot, {'local': 3}, 'Chat'))
            recovery, = Path(directory).glob('*.recovery-*.json')
            recovery.write_text('broken')
            event = types.SimpleNamespace(ignore=unittest.mock.Mock())
            window = types.SimpleNamespace(
                stop_voice=lambda: None, cancel_dictation=lambda: None, _prepare_threads_for_close=lambda: True,
                current_config=lambda: None, save_current_config=lambda **_: True,
                _flush_stream_updates=lambda: None, _close_timer=types.SimpleNamespace(stop=lambda: None),
                _update_buttons=lambda: None, chat_store_read_only=False,
                save_current_conversation=lambda: main.LlamaCppGui._persist(state, snapshot, {'local': 3}, 'Chat'))
            with patch.object(main, 'atomic_write_json', side_effect=OSError('disk full')), \
                    patch.object(main.QMessageBox, 'critical'), \
                    patch.object(main.QFileDialog, 'getSaveFileName', return_value=('', '')):
                main.LlamaCppGui.closeEvent(window, event)
            event.ignore.assert_called_once()
            self.assertEqual(path.read_text(), '{"other":2}')

    def test_modified_recovery_is_replaced_by_a_verified_new_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'chats.json'
            path.write_text('{"old":1}')
            snapshot = SnapshotFile(path)
            snapshot.read()
            path.write_text('{"other":2}')
            state = types.SimpleNamespace(_recovery_cache={}, _needs_reconciliation=set())
            with patch.object(main.QMessageBox, 'warning'):
                self.assertTrue(main.LlamaCppGui._persist(state, snapshot, {'local': 3}, 'Chat'))
                first, = Path(directory).glob('*.recovery-*.json')
                first.write_text('broken')
                self.assertTrue(main.LlamaCppGui._persist(state, snapshot, {'local': 3}, 'Chat'))
            copies = list(Path(directory).glob('*.recovery-*.json'))
            self.assertEqual(len(copies), 2)
            second = next(copy for copy in copies if copy != first)
            self.assertEqual(json.loads(second.read_text()), {'local': 3})

    def test_restoring_old_primary_does_not_clear_conflict_automatically(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text('{"old":1}')
            snapshot = SnapshotFile(path)
            snapshot.read()
            path.write_text('{"other":2}')
            state = types.SimpleNamespace(_recovery_cache={}, _needs_reconciliation=set())
            with patch.object(main.QMessageBox, 'warning'):
                self.assertTrue(main.LlamaCppGui._persist(state, snapshot, {'local': 3}, 'Config'))
                path.write_text('{"old":1}')
                self.assertTrue(main.LlamaCppGui._persist(state, snapshot, {'local': 4}, 'Config'))
            self.assertEqual(path.read_text(), '{"old":1}')
            self.assertEqual(len(list(Path(directory).glob('*.recovery-*.json'))), 2)

    def test_unknown_fields_survive_and_malformed_stats_get_backed_up(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'chats.json'
            data = {'future': {'v': 1}, 'warning': 'user-data', 'conversations': [{
                'id': 'id', 'future_chat': 9, 'last_stats': {'prompt_tokens': 'bad'},
                'messages': [{'sender': 'Tu', 'text': 'ciao', 'extra': 7}],
                'history': [{'role': 'user', 'content': 'ciao', 'extra': 8}]}]}
            raw = json.dumps(data).encode()
            path.write_bytes(raw)
            with patch.object(main, 'CHAT_STORE_PATH', path):
                store = main.load_chat_store()
            chat = store['conversations'][0]
            self.assertEqual(store['_store_extra'], {'future': {'v': 1}, 'warning': 'user-data'})
            self.assertEqual(chat['future_chat'], 9)
            self.assertEqual(chat['messages'][0]['extra'], 7)
            self.assertEqual(chat['history'][0]['extra'], 8)
            self.assertIsNone(chat['last_stats'])
            backup, = Path(directory).glob('*.invalid-*.bak')
            self.assertEqual(backup.read_bytes(), raw)
            self.assertIsNone(main.GenerationStats.from_dict(chat['last_stats']))

    def test_valid_unknown_fields_survive_without_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'chats.json'
            chat = main.new_chat_record()
            chat['history'] = [{'role': 'user', 'content': 'hi', 'extra': 5}]
            chat['last_stats'] = {'prompt_tokens': 3, 'future_stat': 44}
            data = {'future': 2, 'current_id': chat['id'], 'conversations': [chat]}
            path.write_text(json.dumps(data))
            with patch.object(main, 'CHAT_STORE_PATH', path):
                store = main.load_chat_store()
            self.assertFalse(store['warning'])
            self.assertEqual(store['_store_extra']['future'], 2)
            self.assertEqual(store['conversations'][0]['last_stats']['future_stat'], 44)
            self.assertEqual(store['conversations'][0]['history'][0]['extra'], 5)
            self.assertEqual(list(Path(directory).glob('*.bak')), [])

    def test_directory_sync_errors_propagate_except_unsupported(self):
        import errno
        with patch.object(main.os, 'open', return_value=91), \
                patch.object(main.os, 'close'), \
                patch.object(main.os, 'fsync', side_effect=OSError(errno.EINVAL, 'unsupported')):
            main.sync_directory(Path('/unused'))
        with patch.object(main.os, 'open', return_value=91), \
                patch.object(main.os, 'close'), \
                patch.object(main.os, 'fsync', side_effect=OSError(errno.EIO, 'error')):
            with self.assertRaises(OSError):
                main.sync_directory(Path('/unused'))


class GuiRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.QApplication.instance() or main.QApplication([])

    def create_window(self, config_path, chat_path, failing):
        original_read = SnapshotFile.read
        def read(snapshot):
            if snapshot.path in failing:
                raise PermissionError('errore simulato')
            return original_read(snapshot)
        patches = [patch.object(main, 'CONFIG_PATH', config_path),
                   patch.object(main, 'CHAT_STORE_PATH', chat_path),
                   patch.object(SnapshotFile, 'read', read),
                   patch.object(main.LlamaCppGui, '_start_resource_monitor'),
                   patch.object(main.LlamaCppGui, 'load_system_prompts'),
                   patch.object(main.LlamaCppGui, 'refresh_models'),
                   patch.object(main.QMessageBox, 'warning'),
                   patch.object(main.QMessageBox, 'information')]
        stack = __import__('contextlib').ExitStack()
        for item in patches:
            stack.enter_context(item)
        self.addCleanup(stack.close)
        window = main.LlamaCppGui()
        self.addCleanup(window.deleteLater)
        return window

    def test_retry_after_initial_read_errors_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            chat = main.new_chat_record('Conservata')
            main.atomic_write_json(chat_path, {'current_id': chat['id'], 'conversations': [chat]})
            failing = {config_path, chat_path}
            window = self.create_window(config_path, chat_path, failing)
            self.assertTrue(window.chat_store_read_only)
            self.assertFalse(window._config_file.loaded)
            window.system_prompt_combo.addItem("Italiano chiaro")
            main.atomic_write_json(config_path, main.config_payload(window.current_config()))
            before = chat_path.read_bytes()
            failing.clear()
            window.retry_storage()
            self.assertTrue(window._config_file.loaded)
            self.assertFalse(window.chat_store_read_only)
            self.assertEqual(window.conversations[0]['title'], 'Conservata')
            self.assertEqual(chat_path.read_bytes(), before)

    def test_retry_refuses_different_in_memory_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            failing = {config_path}
            window = self.create_window(config_path, chat_path, failing)
            data = main.config_payload(window.current_config())
            data['system_prompt'] = 'diverso dal contenuto in memoria'
            main.atomic_write_json(config_path, data)
            failing.clear()
            window.retry_storage()
            self.assertFalse(window._config_file.loaded)
            self.assertIn('conflict', window._storage_states['Settings'])
            self.assertEqual(json.loads(config_path.read_text()), data)

    def test_retry_after_failed_malformed_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            chat = main.new_chat_record('Valida')
            chat['messages'] = [{'sender': 'Tu', 'text': 'ok'}, 42]
            main.atomic_write_json(chat_path, {'current_id': chat['id'], 'conversations': [chat]})
            real_preserve = main.preserve_bytes
            with patch.object(main, 'preserve_bytes', side_effect=PermissionError('backup')):
                window = self.create_window(config_path, chat_path, set())
            self.assertTrue(window.chat_store_read_only)
            with patch.object(main, 'preserve_bytes', wraps=real_preserve):
                window.retry_storage()
            self.assertFalse(window.chat_store_read_only)
            self.assertEqual(window.conversations[0]['messages'][0]['text'], 'ok')
            backup, = Path(directory).glob('chats.json.invalid-*.bak')
            self.assertEqual(json.loads(backup.read_text())['conversations'][0]['messages'][1], 42)

    def test_retry_after_config_backup_failure_preserves_original(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            original = b'\xff'
            config_path.write_bytes(original)
            with patch.object(main, 'preserve_bytes', side_effect=PermissionError('backup')):
                window = self.create_window(config_path, chat_path, set())
            self.assertFalse(window._config_file.loaded)
            window.system_prompt_combo.addItem('Italiano chiaro')
            window.retry_storage()
            self.assertTrue(window._config_file.loaded)
            backup, = Path(directory).glob('config.json.invalid-*.bak')
            self.assertEqual(backup.read_bytes(), original)
            self.assertEqual(json.loads(config_path.read_text())['system_prompt_name'], 'Italiano chiaro')

    def test_recovery_state_stays_visible_until_reconciled(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            window = self.create_window(config_path, chat_path, set())
            window.system_prompt_combo.addItem('Italiano chiaro')
            main.atomic_write_json(config_path, {'changed': True})
            window.save_current_config(False)
            self.assertIn('recovery copy only', window.storage_label.text())
            copies = list(Path(directory).glob('config.json.recovery-*.json'))
            self.assertEqual(len(copies), 1)
            main.atomic_write_json(config_path, main.config_payload(window.current_config()))
            window.retry_storage()
            self.assertNotIn('Settings', window._storage_states)
            self.assertEqual(window.storage_label.text(), 'Storage: main files')

    def test_config_preserves_unknown_and_backs_up_invalid_values(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            raw = b'{"temperature":"bad", "future_setting":{"nested":3}}'
            config_path.write_bytes(raw)
            window = self.create_window(config_path, chat_path, set())
            backup, = Path(directory).glob('config.json.invalid-*.bak')
            self.assertEqual(backup.read_bytes(), raw)
            self.assertTrue(window.save_current_config(False))
            data = json.loads(config_path.read_text())
            self.assertEqual(data['future_setting'], {'nested': 3})
            self.assertEqual(data['temperature'], 0.7)

    def test_config_failed_backup_never_overwrites_invalid_original(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            raw = b'{"temperature":"bad", "future_setting":5}'
            config_path.write_bytes(raw)
            with patch.object(main, 'preserve_bytes', side_effect=PermissionError('backup')):
                window = self.create_window(config_path, chat_path, set())
                self.assertFalse(window._config_file.loaded)
                self.assertTrue(window.save_current_config(False))
                window.retry_storage()
            self.assertEqual(config_path.read_bytes(), raw)
            recovery, = Path(directory).glob('config.json.recovery-*.json')
            self.assertEqual(json.loads(recovery.read_text())['future_setting'], 5)

    def test_loaded_stats_remain_exact_until_new_stats_arrive(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            chat = main.new_chat_record('Test')
            stats = {'prompt_tokens': '12', 'response_tokens': 2.75, 'future': 'keep'}
            chat['last_stats'] = stats.copy()
            main.atomic_write_json(chat_path, {'current_id': chat['id'], 'conversations': [chat]})
            window = self.create_window(config_path, chat_path, set())
            self.assertTrue(window.save_current_conversation())
            self.assertEqual(json.loads(chat_path.read_text())['conversations'][0]['last_stats'], stats)
            window._handle_generation_stats(main.GenerationStats(prompt_tokens=21, response_tokens=4))
            self.assertTrue(window.save_current_conversation())
            new_stats = json.loads(chat_path.read_text())['conversations'][0]['last_stats']
            self.assertEqual((new_stats['prompt_tokens'], new_stats['response_tokens']), (21, 4))
            self.assertEqual(new_stats['future'], 'keep')

    def test_retry_temporary_config_failure_writes_if_baseline_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            window = self.create_window(config_path, chat_path, set())
            window.system_prompt_combo.addItem('Italiano chiaro')
            self.assertTrue(window.save_current_config(False))
            window.temperature_spin.setValue(1.1)
            real_write = main.atomic_write_json
            def fail_primary(path, payload):
                if path == config_path:
                    raise OSError('temporary')
                return real_write(path, payload)
            with patch.object(main, 'atomic_write_json', side_effect=fail_primary):
                self.assertTrue(window.save_current_config(False))
            window.retry_storage()
            self.assertEqual(json.loads(config_path.read_text())['temperature'], 1.1)
            self.assertNotIn(str(config_path), window._needs_reconciliation)

    def test_retry_concurrent_write_does_not_overwrite_other_instance(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            window = self.create_window(config_path, chat_path, set())
            window.system_prompt_combo.addItem('Italiano chiaro')
            self.assertTrue(window.save_current_config(False))
            window.temperature_spin.setValue(1.1)
            real_write = main.atomic_write_json
            def fail_primary(path, payload):
                if path == config_path:
                    raise OSError('temporary')
                return real_write(path, payload)
            with patch.object(main, 'atomic_write_json', side_effect=fail_primary):
                self.assertTrue(window.save_current_config(False))
            original_write = SnapshotFile.write
            other = {'external': 'important'}
            def concurrent(snapshot, payload, writer):
                if snapshot.path == config_path:
                    real_write(config_path, other)
                return original_write(snapshot, payload, writer)
            with patch.object(SnapshotFile, 'write', concurrent):
                window.retry_storage()
            self.assertEqual(json.loads(config_path.read_text()), other)
            self.assertIn(str(config_path), window._needs_reconciliation)
            recovery = list(Path(directory).glob('config.json.recovery-*.json'))
            self.assertTrue(any(json.loads(item.read_text())['temperature'] == 1.1 for item in recovery))

    def test_retry_temporary_chat_failure_restores_local_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            window = self.create_window(config_path, chat_path, set())
            self.assertTrue(window.save_current_conversation())
            window.chat_messages.append({'sender': 'Tu', 'text': 'locale'})
            real_write = main.atomic_write_json
            def fail_primary(path, payload):
                if path == chat_path:
                    raise OSError('temporary')
                return real_write(path, payload)
            with patch.object(main, 'atomic_write_json', side_effect=fail_primary):
                self.assertTrue(window.save_current_conversation())
            window.retry_storage()
            data = json.loads(chat_path.read_text())
            self.assertEqual(data['conversations'][0]['messages'][0]['text'], 'locale')
            self.assertNotIn(str(chat_path), window._needs_reconciliation)

    def test_retry_concurrent_chat_write_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            window = self.create_window(config_path, chat_path, set())
            self.assertTrue(window.save_current_conversation())
            window.chat_messages.append({'sender': 'Tu', 'text': 'locale'})
            real_write = main.atomic_write_json
            def fail_primary(path, payload):
                if path == chat_path:
                    raise OSError('temporary')
                return real_write(path, payload)
            with patch.object(main, 'atomic_write_json', side_effect=fail_primary):
                self.assertTrue(window.save_current_conversation())
            original_write = SnapshotFile.write
            other = {'external': 'important'}
            def concurrent(snapshot, payload, writer):
                if snapshot.path == chat_path:
                    real_write(chat_path, other)
                return original_write(snapshot, payload, writer)
            with patch.object(SnapshotFile, 'write', concurrent):
                window.retry_storage()
            self.assertEqual(json.loads(chat_path.read_text()), other)
            self.assertIn(str(chat_path), window._needs_reconciliation)
            recovery = list(Path(directory).glob('chats.json.recovery-*.json'))
            self.assertTrue(any(json.loads(item.read_text())['conversations'][0]['messages'][0]['text'] == 'locale' for item in recovery))

    def test_loaded_stats_not_erased_when_generation_has_no_stats(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, chat_path = Path(directory) / 'config.json', Path(directory) / 'chats.json'
            chat = main.new_chat_record('Test')
            chat['last_stats'] = {'prompt_tokens': '12', 'response_tokens': 2.75}
            main.atomic_write_json(chat_path, {'current_id': chat['id'], 'conversations': [chat]})
            window = self.create_window(config_path, chat_path, set())
            window.last_generation_stats = None
            self.assertTrue(window.save_current_conversation())
            self.assertEqual(json.loads(chat_path.read_text())['conversations'][0]['last_stats'], chat['last_stats'])


class GuiSystemPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.QApplication.instance() or main.QApplication([])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / 'system_prompt.json'
        stack = ExitStack()
        self.addCleanup(stack.close)
        for item in (
            patch.object(main, 'DATA_DIR', self.root),
            patch.object(main, 'CONFIG_PATH', self.root / 'config.json'),
            patch.object(main, 'CHAT_STORE_PATH', self.root / 'chats.json'),
            patch.object(main.LlamaCppGui, '_start_resource_monitor'),
            patch.object(main.LlamaCppGui, 'refresh_models'),
            patch.object(main.QMessageBox, 'critical'),
            patch.object(main.QMessageBox, 'information'),
        ):
            stack.enter_context(item)
        self.warning = stack.enter_context(patch.object(main.QMessageBox, 'warning'))
        self.window = main.LlamaCppGui()
        self.addCleanup(self.window.deleteLater)

    def edit_prompt(self, name='New', text='Draft text'):
        self.window.system_prompt_combo.setCurrentText(name)
        self.window.system_prompt_edit.setPlainText(text)

    def load(self, path):
        self.window.system_prompt_file_edit.setText(str(path))
        self.window.load_system_prompts()

    def assert_save_conflict(self):
        self.warning.reset_mock()
        self.window.save_system_prompt()
        self.warning.assert_called_once()
        self.assertIn('Saving blocked', self.warning.call_args.args[2])
        self.assertEqual(self.window.system_prompt_edit.toPlainText(), 'Draft text')

    def test_create_and_update_prompt_file(self):
        self.edit_prompt('First', 'Original text')
        self.window.save_system_prompt()
        self.edit_prompt('Second', 'Another prompt')
        self.window.save_system_prompt()
        self.edit_prompt('First', 'Updated text')
        self.window.save_system_prompt()
        self.assertEqual(main.parse_system_prompts(self.path),
                         {'First': 'Updated text', 'Second': 'Another prompt'})
        self.assertFalse(list(self.root.glob('*.bak')))
        self.warning.assert_not_called()

    def test_failed_load_preserves_existing_file(self):
        for original in (b'invalid JSON', b'\xff', b'42', b'{"prompts":[42]}',
                         b'[' * 2000 + b']' * 2000):
            with self.subTest(original=original):
                self.path.write_bytes(original)
                self.load(self.path)
                self.edit_prompt()
                self.assert_save_conflict()
                self.assertEqual(self.path.read_bytes(), original)
                self.assertNotIn('New', self.window.system_prompts)

    def test_duplicate_json_keys_block_saving_until_corrected(self):
        originals = (
            b'{"prompts":[{"name":"First","prompt":"One"}],'
            b'"prompts":[{"name":"Second","prompt":"Two"}]}',
            b'{"prompts":[{"name":"First","prompt":"One","prompt":"Two"}]}',
            b'{"First":"One","First":"Two"}',
        )
        for original in originals:
            with self.subTest(original=original):
                self.path.write_bytes(original)
                self.warning.reset_mock()
                self.load(self.path)
                self.warning.assert_called_once()
                self.assertIn('Duplicate JSON key', self.warning.call_args.args[2])
                self.edit_prompt()
                self.assert_save_conflict()
                self.assertEqual(self.path.read_bytes(), original)

        main.save_system_prompts(self.path, {'First': 'One', 'Second': 'Two'})
        self.load(self.path)
        self.edit_prompt()
        self.warning.reset_mock()
        self.window.save_system_prompt()
        self.assertEqual(main.parse_system_prompts(self.path),
                         {'First': 'One', 'Second': 'Two', 'New': 'Draft text'})
        self.warning.assert_not_called()

    def test_read_error_prevents_overwrite_even_after_permission_restored(self):
        original = b'{"prompts":[{"name":"First","prompt":"Original text"}]}'
        self.path.write_bytes(original)
        with patch.object(SnapshotFile, 'read', side_effect=PermissionError('simulated')), \
                patch.object(Path, 'read_bytes', side_effect=PermissionError('simulated')):
            self.load(self.path)
        self.edit_prompt()
        self.assert_save_conflict()
        self.assertEqual(self.path.read_bytes(), original)

    def test_read_only_file_can_still_supply_prompts(self):
        main.save_system_prompts(self.path, {'First': 'Original text'})
        original = self.path.read_bytes()
        with patch.object(SnapshotFile, 'read', side_effect=PermissionError('simulated')):
            self.load(self.path)
        self.assertEqual(self.window.system_prompts, {'First': 'Original text'})
        self.warning.assert_called_once()
        self.edit_prompt()
        self.assert_save_conflict()
        self.assertEqual(self.path.read_bytes(), original)

    def test_changed_path_requires_loading_existing_destination(self):
        main.save_system_prompts(self.path, {'First': 'Original text'})
        self.load(self.path)
        before = self.path.read_bytes()
        other = self.root / 'other.json'
        main.save_system_prompts(other, {'Other': 'Another prompt'})
        other_before = other.read_bytes()
        self.window.system_prompt_file_edit.setText(str(other))
        self.edit_prompt()
        self.assert_save_conflict()
        self.assertEqual(other.read_bytes(), other_before)
        self.assertEqual(self.path.read_bytes(), before)
        self.load(other)
        self.edit_prompt()
        self.window.save_system_prompt()
        self.assertEqual(main.parse_system_prompts(other),
                         {'Other': 'Another prompt', 'New': 'Draft text'})
        self.assertEqual(self.path.read_bytes(), before)

    def test_new_destination_can_be_created(self):
        other = self.root / 'new-folder' / 'other.json'
        self.window.system_prompt_file_edit.setText(str(other))
        self.edit_prompt()
        self.window.save_system_prompt()
        self.assertEqual(main.parse_system_prompts(other), {'New': 'Draft text'})
        self.assertFalse(self.path.exists())

    def test_external_modification_and_deletion_are_conflicts(self):
        main.save_system_prompts(self.path, {'First': 'Original text'})
        self.load(self.path)
        self.edit_prompt()
        main.save_system_prompts(self.path, {'External': 'Another prompt'})
        modified = self.path.read_bytes()
        self.assert_save_conflict()
        self.assertEqual(self.path.read_bytes(), modified)
        self.path.unlink()
        self.assert_save_conflict()
        self.assertFalse(self.path.exists())

    def test_external_creation_after_loading_missing_file_is_conflict(self):
        self.edit_prompt()
        main.save_system_prompts(self.path, {'External': 'Another prompt'})
        original = self.path.read_bytes()
        self.assert_save_conflict()
        self.assertEqual(self.path.read_bytes(), original)

    def test_legacy_prompt_data_is_preserved_before_normalization(self):
        original = b'{"prompts":[{"title":"First","system_prompt":"Original text","extra":42}]}'
        self.path.write_bytes(original)
        self.load(self.path)
        self.edit_prompt()
        with patch.object(main, 'preserve_bytes', side_effect=PermissionError('simulated')):
            self.window.save_system_prompt()
        self.assertEqual(self.path.read_bytes(), original)
        self.assertNotIn('New', self.window.system_prompts)
        self.window.save_system_prompt()
        backup, = self.root.glob('system_prompt.json.invalid-*.bak')
        self.assertEqual(backup.read_bytes(), original)
        self.assertEqual(main.parse_system_prompts(self.path),
                         {'First': 'Original text', 'New': 'Draft text'})
