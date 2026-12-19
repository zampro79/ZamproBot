import base64
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import documents


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg e ffprobe richiesti')
class RealVideoFrameTests(unittest.TestCase):
    def test_short_video_at_various_frame_rates(self):
        with tempfile.TemporaryDirectory() as directory:
            for rate, duration in (('0.5', '2'), ('2', '2'), ('10', '2'), ('2', '0.2')):
                with self.subTest(rate=rate, duration=duration):
                    path = Path(directory) / f'video-{rate}-{duration}.mp4'
                    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                                    f'color=c=blue:s=64x64:r={rate}', '-t', duration,
                                    '-c:v', 'mpeg4', '-y', str(path)],
                                   check=True, capture_output=True, timeout=15)
                    transcript, images = documents.video_content(path)
                    self.assertEqual(transcript, 'Video without an audio track.')
                    self.assertEqual(len(images), 4)
                    self.assertTrue(all(item.startswith('data:image/jpeg;base64,') and
                                        len(item) > 100 for item in images))

    def test_last_sample_uses_actual_last_frame_at_two_fps(self):
        with tempfile.TemporaryDirectory() as directory:
            path, expected = Path(directory) / 'video.mp4', Path(directory) / 'last.jpg'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=s=64x64:r=2', '-t', '2', '-c:v', 'mpeg4',
                            '-y', str(path)], check=True, capture_output=True, timeout=15)
            documents.extract_video_frame(['ffmpeg', '-v', 'error', '-ss', '1.5', '-i', str(path),
                                           '-frames:v', '1', '-vf', 'scale=768:-2',
                                           '-pix_fmt', 'yuvj420p', '-y', str(expected)])
            _transcript, images = documents.video_content(path)
            self.assertEqual(base64.b64decode(images[-1].split(',', 1)[1]), expected.read_bytes())


class FrameFallbackTests(unittest.TestCase):
    def test_stop_after_empty_seek_does_not_retry(self):
        stopped = threading.Event()
        calls = []
        def extract(command, _stopped):
            calls.append(command)
            stopped.set()
        with patch.object(documents, 'media_info', return_value=(2, False)), \
             patch.object(documents, 'extract_video_frame', side_effect=extract):
            with self.assertRaises(InterruptedError):
                documents.video_content(Path('/unused'), stopped.is_set)
        self.assertEqual(len(calls), 1)

    def test_ffmpeg_failure_is_reported_without_retries(self):
        error = subprocess.CalledProcessError(1, ['ffmpeg'])
        with patch.object(documents, 'media_info', return_value=(2, False)), \
             patch.object(documents, 'extract_video_frame', side_effect=error) as extract:
            with self.assertRaisesRegex(ValueError, 'Unable to extract'):
                documents.video_content(Path('/unused'))
        extract.assert_called_once()
