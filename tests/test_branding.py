import unittest
from pathlib import Path

import main


class BrandingAndPathsTests(unittest.TestCase):
    def test_data_directory_follows_project_location(self):
        self.assertEqual(main.DATA_DIR, Path(main.__file__).resolve().parent / 'data')
        self.assertEqual(main.DEFAULT_SYSTEM_PROMPT_PATH, main.DATA_DIR / 'system_prompt.json')
