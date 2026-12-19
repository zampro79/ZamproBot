import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
from persistence import SnapshotFile


class DataDirectoryTests(unittest.TestCase):
    def test_fixed_location_is_independent_of_working_directory(self):
        expected = Path(main.__file__).resolve().parent / 'data'
        with tempfile.TemporaryDirectory() as directory:
            old = Path.cwd()
            try:
                os.chdir(directory)
                self.assertEqual(main.DATA_DIR, expected)
                self.assertEqual(main.CONFIG_PATH, expected / 'config.json')
                self.assertEqual(main.CHAT_STORE_PATH, expected / 'chats.json')
            finally:
                os.chdir(old)

    def test_create_and_read_write_data(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'data'
            with patch.object(main, 'DATA_DIR', data), patch.object(main.QMessageBox, 'critical') as error:
                self.assertTrue(main.prepare_data_location())
                error.assert_not_called()
            for name in ('config.json', 'chats.json'):
                snapshot = SnapshotFile(data / name)
                self.assertIsNone(snapshot.read())
                snapshot.write({'test': True}, main.atomic_write_json)
                self.assertEqual(json.loads(snapshot.read()), {'test': True})

    def test_failure_does_not_continue_or_change_existing_data(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'data'
            data.mkdir()
            config = data / 'config.json'
            config.write_text('{"preserved": true}')
            with patch.object(main, 'DATA_DIR', data), \
                 patch.object(main.tempfile, 'TemporaryFile', side_effect=PermissionError('read-only')), \
                 patch.object(main.QMessageBox, 'critical') as error:
                self.assertFalse(main.prepare_data_location())
            self.assertIn(str(data), error.call_args.args[2])
            self.assertEqual(config.read_text(), '{"preserved": true}')

    def test_incomplete_migration_blocks_opening_partial_data(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'data'
            data.mkdir()
            (data / '.migration-in-progress.json').write_text('{}')
            with patch.object(main, 'DATA_DIR', data), patch.object(main.QMessageBox, 'critical') as error:
                self.assertFalse(main.prepare_data_location())
            self.assertIn('manual recovery', error.call_args.args[2])

    def test_startup_stops_before_constructing_window_on_error(self):
        with patch.object(main, 'QApplication') as application, \
             patch.object(main, 'prepare_data_location', return_value=False), \
             patch.object(main, 'LlamaCppGui') as window:
            main.main()
            application.return_value.exec.assert_not_called()
            window.assert_not_called()

    def test_symlink_or_nondirectory_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / 'target'
            target.mkdir()
            data = root / 'data'
            data.symlink_to(target, target_is_directory=True)
            with patch.object(main, 'DATA_DIR', data), patch.object(main.QMessageBox, 'critical'):
                self.assertFalse(main.prepare_data_location())
            data.unlink()
            data.write_text('existing')
            with patch.object(main, 'DATA_DIR', data), patch.object(main.QMessageBox, 'critical'):
                self.assertFalse(main.prepare_data_location())
            self.assertEqual(data.read_text(), 'existing')
