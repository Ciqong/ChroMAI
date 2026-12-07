"""Regression checks for candidate reuse, review replay and inference-only acceleration."""
from fractions import Fraction
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from maichart.composer_v2 import phrase_search
from maichart.composer_v2.generate import _new_guard
from maichart.composer_v2.inference_runtime import CpuInt8Decoder, generation_device
from maichart.event_timing import EventPoint, EventTempo
from maichart.levare.review import _native_replay


class BatchManifestTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'Windows file sharing')
    def test_polled_manifest_retries_and_preserves_last_complete_report(self):
        from maichart.composer_v2.batch_generate import _write

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'batch.json'
            report = {'count': 1, 'status': 'running', 'output': path}
            _write(path, report)
            report['status'] = 'completed'
            with path.open(encoding='utf-8') as reader:
                self.assertEqual(json.load(reader)['status'], 'running')
                with patch('maichart.training.dataset_catalog.time.sleep', side_effect=lambda _: reader.close()) as retry:
                    _write(path, report)
                retry.assert_called_once()
            published = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual((published['status'], published['output']), ('completed', str(path)))

            report['status'] = 'failed'
            with path.open(encoding='utf-8'), patch('maichart.training.dataset_catalog.time.sleep'):
                with self.assertRaises(PermissionError):
                    _write(path, report)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), published)
            self.assertEqual(list(Path(tmp).iterdir()), [path])


class GenerationAccelerationTests(unittest.TestCase):
    def test_single_and_queue_forward_fast_modes(self):
        from maichart.composer_v2.generate import parser
        from maichart.webui.composer_v2_api import prepare_generation
        from maichart.webui.generation_queue import _prepare

        with TemporaryDirectory() as tmp:
            checkpoint, audio = Path(tmp)/'model.pt', Path(tmp)/'audio.wav'
            checkpoint.touch()
            audio.touch()
            inspections = {(checkpoint, 'levare_v1'): dict(valid=True, sequence_policy='continuous_events_v1')}
            runtime = SimpleNamespace(GENERATED_ROOT=Path(tmp))
            config = dict(model_family='levare_v1', checkpoint=str(checkpoint), audio=str(audio),
                          candidates=4, reuse_candidate_phrase=True, inference_backend='cpu-int8',
                          intercept_tap_on_slide=True, intercept_slide_head_tap=True)
            args, _, _ = prepare_generation(config, runtime=runtime, inspections=inspections, preview=True)
            jobs, commands = _prepare(dict(songs=[dict(id='song', settings=config)]), runtime, inspections=inspections)
            self.assertEqual(jobs[0]['status'], 'queued', jobs[0].get('error'))
            for command in (args, commands[0][0]):
                options = parser().parse_args(command[2:])
                self.assertEqual(options.candidates, 4)
                self.assertTrue(options.reuse_candidate_phrase)
                self.assertTrue(options.intercept_tap_on_slide and options.intercept_slide_head_tap)
                self.assertEqual(options.inference_backend, 'cpu-int8')
            del config['reuse_candidate_phrase']
            args, _, _ = prepare_generation(config, runtime=runtime, inspections=inspections, preview=True)
            self.assertFalse(parser().parse_args(args[2:]).reuse_candidate_phrase)

    def test_cached_torch_choice_skips_openvino_model_load_and_probe(self):
        from maichart.composer_v2.openvino_decoder import DecoderRuntime
        cfg = SimpleNamespace(to_dict=lambda: {})
        model = SimpleNamespace(decoder=torch.nn.ModuleList(), config=cfg)
        core = SimpleNamespace(available_devices=[])
        ov = SimpleNamespace(Core=lambda: core, __version__='test')
        with TemporaryDirectory() as tmp:
            runtime = DecoderRuntime(model, SimpleNamespace(cache_dir=tmp))
            selection = '{"selected":"torch","cpu_threads":2}'
            with patch.dict('sys.modules', openvino=ov), patch.object(Path, 'read_text', return_value=selection), \
                    patch.object(runtime, '_ir', side_effect=AssertionError('loaded IR')), \
                    patch.object(runtime, '_torch_runner', side_effect=AssertionError('ran probe')), \
                    patch.object(torch, 'set_num_threads'):
                runtime._select([])
            self.assertTrue(runtime.report['cached_selection'])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_feature_graph_matches_eager_across_rewind_and_hidden_tokens(self):
        from maichart.composer_v2.cuda_decoder import _HistoryGraph
        from maichart.composer_v2.hand_plan import HandPlan
        from maichart.composer_v2.spatial_history import DiskSpatialHistory
        from maichart.composer_v2.stream_codec import StreamCodec

        codec = StreamCodec.fit(['1', '2', 'A1', '4h[8:1]', '1-6[4:1]'])
        points = [EventPoint(i, s) for i,s in enumerate(('1', '4h[8:1]', '1-6[4:1]', '2/A1'))]
        tokens = [codec.bos_id, codec.ctx_id, codec.tgt_id, *codec.encode_points(points)]
        ids = torch.tensor([tokens], device='cuda')
        beats = torch.tensor([codec.token_clocks(tokens, cursor=0)], dtype=torch.float32, device='cuda')
        hidden = torch.randn(1, len(tokens), 16, device='cuda')
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[:, 8] = False
        with torch.inference_mode():
            for module in (DiskSpatialHistory(codec, 16), HandPlan(codec, 16)):
                module = module.cuda().eval()
                inputs = (ids, beats, mask) if isinstance(module, DiskSpatialHistory) else (hidden, ids, mask)
                tensors = lambda a, b: tuple(value[:, a:b] for value in inputs)
                ref, live = {}, {}
                for state in (ref, live):
                    module.history_step(tensors(0, 3), state, 0)
                graph = _HistoryGraph(module.history_step, tensors(3, 4), live, 3)
                for index in (*range(3, len(tokens)), *range(6, 13)):
                    row = tensors(index, index + 1)
                    expected = module.history_step(row, ref, index)
                    actual = graph.run(row, live, index)
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
                    for name in ref:
                        torch.testing.assert_close(live[name][:, index], ref[name][:, index], rtol=2e-5, atol=2e-5)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_rejecting_nonfinite_logits_preserves_private_rng(self):
        from maichart.composer_v2.generate import _sample
        rng = torch.Generator(device='cuda').manual_seed(51)
        before = rng.get_state()
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            _sample(torch.tensor([0., float('nan')], device='cuda'), (0, 1), rng, .9, .9)
        self.assertTrue(torch.equal(before, rng.get_state()))

    def test_only_scored_events_are_reused_with_their_own_physical_proofs(self):
        def compare(use_span, first=0):
            more_beats = iter((1, 2, 3, 4))
            sampler = SimpleNamespace(codec=SimpleNamespace(eos_id=-1, decode_points=lambda ids: ids),
                                      max_tokens=10000, _rewind=lambda target: None)
            def propose(current, cursor, end, fixed=None):
                return [fixed if fixed else EventPoint(next(more_beats), '1')]
            sampler.propose = propose
            args = SimpleNamespace(phrase_search='layout', phrase_beats=4, phrase_commit_beats=1,
                                   reuse_candidate_phrase=use_span)
            point = EventPoint(first, '1')
            guard = ()
            with patch.object(phrase_search, 'rank', return_value=(.5, {})):
                queue, evidence, _ = phrase_search.trial_search(sampler, [], [], guard, (point, [point]),
                    args=args, song=SimpleNamespace(clock=SimpleNamespace(at=float)), tempo=[],
                    end=Fraction(12), count=2, make_sampler=None,
                    check_window=lambda previous, rows, details: (previous + tuple(rows), None))
            for row in queue:
                guard = phrase_search.checked_event_guard(row, guard)
                self.assertIsNotNone(guard)
            self.assertEqual(evidence['evaluated_candidates'], 2)
            return [row[0].beat for row in queue]

        self.assertEqual(compare(False), [0, 1])
        self.assertEqual(compare(True), [0, 1, 2, 3])
        self.assertEqual(compare(True, first=8), [8])  # A genuine rest crosses the boundary.

    def test_review_replays_everything_from_the_first_changed_event(self):
        points = [EventPoint(Fraction(i, 4), str(i % 8 + 1)) for i in range(150)]
        factory = lambda: _new_guard([EventTempo(0, 120.)], 0., 24.)
        original = tuple((point.beat, point.note_text) for point in points)
        snapshots = {}
        _, baseline = _native_replay(points, factory, snapshots=snapshots)
        self.assertFalse(baseline)
        self.assertIn(128, snapshots)
        for start in (3, 63, 64, 127, 128):
            for text in ('5', '7h[4:4]'):
                candidate = points.copy()
                candidate[start] = EventPoint(points[start].beat, text)
                candidate[start+1] = EventPoint(points[start+1].beat, '7')
                full, conflicts = _native_replay(candidate, factory, baseline)
                cached, found = _native_replay(candidate, factory, baseline, snapshots=snapshots, original=original)
                self.assertEqual(found, conflicts)
                self.assertEqual(cached is None, text.startswith('7h'))
                self.assertEqual(cached is None, full is None)
                if full:
                    self.assertEqual(cached.prefix, full.prefix)
                    self.assertEqual(cached.checks, full.checks)

    @unittest.skipIf(torch.backends.quantized.engine == 'none', 'CPU quantization unavailable')
    def test_fast_cpu_weights_are_private_and_repacked_after_reset(self):
        layers = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(12, 8))]).eval()
        with torch.inference_mode():
            runtime = CpuInt8Decoder(layers)
            quantized = runtime.decoder_layers
            self.assertIs(quantized, runtime.decoder_layers)
            self.assertIsInstance(layers[0][0], torch.nn.Linear)
            self.assertEqual(quantized[0][0].weight().dtype, torch.qint8)
            old = quantized[0][0].weight().dequantize()
            layers[0][0].weight.add_(1.)
            runtime.reset()
            self.assertFalse(torch.equal(runtime.decoder_layers[0][0].weight().dequantize(), old))
        self.assertEqual(generation_device('auto', 'cpu-int8', True), 'cpu')
        self.assertEqual(generation_device('auto', 'auto', True), 'cuda')
        with self.assertRaises(ValueError):
            generation_device('cuda', 'cpu-int8', True)


if __name__ == '__main__':
    unittest.main()
