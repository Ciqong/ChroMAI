"""Portable regression checks for Levare training speed and memory policies."""
import unittest

import numpy as np
import torch

from maichart.composer_v2.audio import AudioFeatures
from maichart.composer_v2.train import _rescale_gradients
from maichart.composer_v2.training_memory import RecentCudaTiming, auto_replay_mode


class TrainingRuntime(unittest.TestCase):
    def test_training_and_preview_match_the_original_audio_interpolation(self):
        rng = np.random.default_rng(93)
        times = np.cumsum(rng.uniform(.006, .018, 853))
        values = rng.uniform(-600, 600, (len(times), 1024)).astype(np.float16)
        values.flags.writeable = False
        bank = AudioFeatures(values[:, :98], times, values, times, times[-1], {'backend': 'mert'})
        # Unsorted queries, exact source times, repeated positions and both song edges.
        for size in (0, 1, 255, 256, 257, 1073):
            query = np.r_[[-1., times[-1]+1., times[2], times[2]], rng.uniform(0., times[-1], size)][:size]
            right = np.searchsorted(times, query, side='right')
            left = (right - 1).clip(0, len(times)-1)
            right = right.clip(0, len(times)-1)
            w = ((query-times[left]) / np.maximum(times[right]-times[left], 1e-12)).clip(0, 1)[:, None]
            gold = (values[left].astype(np.float32)*(1.-w) + values[right].astype(np.float32)*w).astype(np.float32)
            for sample in (bank.sample_training_window, bank.sample):
                mel, semantic, valid = sample(query)
                np.testing.assert_array_equal(semantic, gold)
                np.testing.assert_array_equal(mel, gold[:, :98])
                np.testing.assert_array_equal(valid, (query >= 0.) & (query <= times[-1]))

    def test_gradient_scaling_including_unused_parameters(self):
        devices = ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']
        for name in devices:
            device = torch.device(name)
            with self.subTest(device=name):
                params = [torch.nn.Parameter(torch.empty(8, 7, device=device)) for _ in range(3)]
                _rescale_gradients(params, .125, device)
                params[0].grad = torch.randn(8, 7, device=device)
                params[1].grad = torch.randn(7, 8, device=device).T
                factor = 1024. / 13004.7
                expected = [p.grad * factor for p in params[:2]]
                _rescale_gradients(params, factor, device)
                for actual, ref in zip(params[:2], expected):
                    torch.testing.assert_close(actual.grad, ref, rtol=0, atol=0)
                self.assertIsNone(params[2].grad)

    def test_memory_pressure_and_recovery(self):
        mode = 'default'
        for gib, expected in [(2.7, 'default'), (3., 'single_attention'), (2.1, 'single_attention'),
                              (1.7, 'local_audio'), (1., 'local_audio'), (2.3, 'local_audio'),
                              (2.8, 'default'), (4., 'single_attention')]:
            mode = auto_replay_mode(gib * 2**30, mode, width=768, token_slots=0, local_rows=0, allow_single=True)
            self.assertEqual(mode, expected)
        shape = dict(width=768, token_slots=5*1500, local_rows=220*57)
        self.assertEqual(auto_replay_mode(3.1*2**30, 'default', **shape, allow_single=True), 'default')
        self.assertEqual(auto_replay_mode(4*2**30, 'default', **shape, allow_single=True), 'single_attention')
        self.assertEqual(auto_replay_mode(4*2**30, 'default', **shape, allow_single=False), 'default')
        self.assertEqual(auto_replay_mode(2.1*2**30, 'default', **shape, allow_single=True), 'local_audio')

    def test_rolling_window_and_update_denominator(self):
        class Stamp(float):
            def elapsed_time(self, other):
                return other - self

        recent = RecentCudaTiming()
        for i in range(121):
            update = i % 6 == 0
            recent.add(Stamp(0), Stamp(10), Stamp(30), Stamp(31) if update else None,
                       Stamp(35) if update else None, wall=100 if i == 0 else .05, data_wait=.01,
                       samples=5, input_slots=600, audio_tiles=30, edit=False, pairs=0,
                       replay='single_attention' if i > 100 else 'local_audio')
        result = recent.summary()
        self.assertEqual(result['batches'], 120)
        self.assertEqual(result['update_attempts'], 20)
        self.assertEqual(result['single_replay_batches'], 20)
        self.assertEqual(result['local_replay_batches'], 100)
        self.assertEqual(result['optimizer_ms_per_attempt'], 4)
        self.assertEqual(result['padded_tokens_per_sample'], 120)
        self.assertAlmostEqual(result['samples_per_sec'], 100)
        recent.include_sync_wait(.12)
        self.assertAlmostEqual(recent.summary()['wall_sec_per_batch'], .051)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
