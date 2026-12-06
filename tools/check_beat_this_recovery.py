"""Regression checks for automatic recovery of the tempo detector."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from maichart.composer import beat_this_setup, structure_backend
from maichart.composer_v2 import tempo
from maichart.webui import startup_check


class BeatThisRecoveryTests(unittest.TestCase):
    @patch.object(beat_this_setup, 'automatic_setup_disabled', return_value=False)
    def test_shared_download_and_atomic_replacement(self, _offline):
        weights = b'an entire weight file'
        with TemporaryDirectory() as temporary, patch.multiple(
            beat_this_setup, CHECKPOINT_BYTES=len(weights), CHECKPOINT_SHA256=hashlib.sha256(weights).hexdigest(),
        ):
            path = Path(temporary) / 'beat_this-final0.ckpt'
            path.write_bytes(b'partial old weights')
            with patch.object(beat_this_setup, 'urlopen', side_effect=lambda *a, **kw: io.BytesIO(weights)) as download:
                with ThreadPoolExecutor(2) as pool:
                    result = list(pool.map(beat_this_setup.restore_checkpoint, [path, path]))
                self.assertCountEqual([item['status'] for item in result], ['ready', 'restored'])
                download.assert_called_once()
            self.assertEqual(path.read_bytes(), weights)
            self.assertEqual(list(path.parent.glob('*.tmp')), [])

    @patch.object(beat_this_setup, 'automatic_setup_disabled', return_value=False)
    def test_bad_or_interrupted_download_does_not_publish_and_can_retry(self, _offline):
        weights = b'expected'
        for response in (OSError('network unavailable'), io.BytesIO(b'invalid!')):
            with TemporaryDirectory() as temporary, patch.multiple(
                beat_this_setup, CHECKPOINT_BYTES=len(weights), CHECKPOINT_SHA256=hashlib.sha256(weights).hexdigest(),
            ):
                path = Path(temporary) / 'beat_this-final0.ckpt'
                path.write_bytes(b'old')
                with patch.object(beat_this_setup, 'urlopen', side_effect=[response]) as download:
                    self.assertEqual(beat_this_setup.restore_checkpoint(path)['status'], 'failed')
                    timestamp = time.time() + 1.
                    os.utime(path.with_suffix('.repair-error.txt'), (timestamp, timestamp))
                    self.assertEqual(beat_this_setup.restore_checkpoint(path)['status'], 'failed')
                    download.assert_called_once()
                self.assertEqual(path.read_bytes(), b'old')
                self.assertEqual(list(path.parent.glob('*.tmp')), [])
                with (
                    patch.object(beat_this_setup, 'RETRY_SECONDS', 0),
                    patch.object(beat_this_setup, 'urlopen', return_value=io.BytesIO(weights)),
                ):
                    self.assertEqual(beat_this_setup.restore_checkpoint(path)['status'], 'restored')
                self.assertEqual(path.read_bytes(), weights)

    def test_detection_uses_restored_backend_instead_of_previous_fallback_cache(self):
        beats = np.arange(1, 21, dtype=float) * .4 + .2
        fallback = dict(name='native_multicycle_v1', fallback='local checkpoint does not exist: test')
        primary = dict(name='beat_this_raw_logits_v1', fps=50, checkpoint_sha256=beat_this_setup.CHECKPOINT_SHA256)
        with TemporaryDirectory() as temporary, patch.dict('os.environ', {'MAICHART_BEAT_THIS_CHECKPOINT': ''}):
            path = Path(temporary) / 'song.wav'
            path.write_bytes(b'detector fixture')
            with (
                patch.object(tempo, '_acoustic', return_value=(beats, {})),
                patch.object(structure_backend, 'backend_identity', return_value=fallback.copy()),
            ):
                self.assertIn('librosa', tempo._detect(path, path.parent, 'cpu')[1]['backend']['name'])
            with (
                patch.dict('sys.modules', {'beat_this.inference': SimpleNamespace(Audio2Frames=object)}),
                patch.object(structure_backend, '_discover_backend_identity', side_effect=[fallback, primary]),
                patch.object(beat_this_setup, 'restore_checkpoint', return_value={'status': 'restored'}),
                patch.object(tempo, '_beat_this', return_value=(beats, {})) as detect,
            ):
                _, report = tempo._detect(path, path.parent, 'cpu')
                detect.assert_called_once()
            self.assertEqual(report['backend'], primary)
            self.assertEqual(report['beat_this_recovery']['status'], 'restored')
            with (
                patch.object(structure_backend, '_discover_backend_identity', return_value=primary),
                patch.object(tempo, '_beat_this', side_effect=AssertionError('discarded reusable cache')),
            ):
                _, report = tempo._detect(path, path.parent, 'cpu')
            self.assertTrue(report['cache_hit'])
            self.assertNotIn('beat_this_recovery', report)

    def test_offline_and_manual_weights_are_respected(self):
        with (
            patch.dict('os.environ', {'MAICHART_BEAT_THIS_OFFLINE': '1'}),
            patch.object(beat_this_setup, 'urlopen', side_effect=AssertionError('unexpected network access')),
        ):
            self.assertEqual(beat_this_setup.restore_checkpoint(Path('unused'))['status'], 'disabled')
        custom = {'name': 'beat_this_raw_logits_v1', 'checkpoint_sha256': 'custom'}
        with (
            patch.dict('os.environ', {'MAICHART_BEAT_THIS_CHECKPOINT': 'custom.ckpt'}),
            patch.object(beat_this_setup, 'restore_checkpoint', side_effect=AssertionError('custom checkpoint modified')),
        ):
            self.assertEqual(structure_backend._recover_timing_backend(custom), custom)

    @patch.object(beat_this_setup, 'automatic_setup_disabled', return_value=False)
    def test_launcher_installs_only_missing_detector_packages(self, _offline):
        with (
            patch.object(startup_check.importlib.util, 'find_spec', side_effect=lambda name: name != 'beat_this' or None),
            patch.object(startup_check.subprocess, 'run') as run,
        ):
            self.assertEqual(startup_check.main(['--prepare-timing']), 0)
            command = run.call_args.args[0]
            self.assertEqual(command[-1], 'beat-this==1.1.0')
            self.assertIn('--no-deps', command)
            self.assertFalse(any(arg.startswith(('torch==', 'torchaudio==')) for arg in command))


if __name__ == '__main__':
    unittest.main()
