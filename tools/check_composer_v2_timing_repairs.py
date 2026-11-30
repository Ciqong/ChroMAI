"""Exercise exact playback export and the opt-in timing resampler without model weights."""
from fractions import Fraction as F
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from maichart.composer_v2.gap_recovery import MusicGapRecovery
from maichart.composer_v2.stream_codec import StreamCodec
from maichart.composer_v2.stream_generate import EventSampler
from maichart.event_timing import EventPoint, EventTempo, parse_event_chart_text
from maichart.generation.event_compile import compile_event_points, write_playable_chart
from maichart.generation.playback_grid import MAX_DIVISION, PlaybackGridError, compatible_document
from maichart.tempo_clock import TempoClock


def check_export(directory):
    positions = [F(500499, 385), F(57046715969719933, 43882170892560), F(2176502083501, 1674232560)]
    points = [EventPoint(b, s) for b, s in zip(positions, ('7-3[4:1]/A7', '3h[8:1]', '1/8'))]
    metadata = dict(tempo_changes=[EventTempo(F(0), 174.)], end_beat=F(1301), difficulty=6)
    original, _ = compile_event_points(points, **metadata, build_ir=False)
    old_chart = parse_event_chart_text(original, 6)
    path = write_playable_chart(directory/'maidata.txt', points, **metadata)
    for candidate in (compatible_document(original), path.read_text('utf-8')):
        assert parse_event_chart_text(candidate, 6) == old_chart
        assert max(map(int, re.findall(r'\{(\d+)\}', candidate))) <= MAX_DIVISION
    before = path.read_bytes()
    tiny = [EventPoint(F(0), '1'), EventPoint(F(1, 2147483659), '2')]
    try:
        write_playable_chart(path, tiny, **metadata)
    except PlaybackGridError:
        backup = json.loads(next(directory.glob('*.chart.json')).read_text('utf-8'))
        assert backup['points'] == [p.to_dict() for p in tiny] and path.read_bytes() == before
    else:
        raise AssertionError('An unrepresentable interval was silently changed')


def check_gap(enabled, *, audible=True, occupied=0., jump=40, expected=40):
    clock = TempoClock([EventTempo(F(0), 120.)])
    audio = SimpleNamespace(duration_sec=30., mel_times_sec=np.arange(3000)/100,
                            mel=np.full((3000,98), float(audible), np.float32))
    sampler = EventSampler.__new__(EventSampler)
    sampler.codec = StreamCodec.fit(['1'])
    sampler._rewind = lambda target: None
    sampler._forward_guard = lambda: None
    sampler._active_guard = SimpleNamespace(prefix=[(None, 0., occupied, occupied > 0.)])
    gate = MusicGapRecovery(SimpleNamespace(audio=audio, clock=clock))
    sampler.gap_recovery = gate if enabled else None
    def pick(tokens, allowed, *, action=False):
        beat = 6 if sampler._gap_bounds else jump
        plan = sampler.codec.encode_points([EventPoint(F(beat), '1')])
        choice = plan[len(tokens)]
        assert choice in allowed
        return choice
    sampler.next = pick
    result = sampler.propose([], F(4), F(60))
    assert sampler.codec.decode_points(result) == [EventPoint(F(expected), '1')]
    assert len(gate.corrections) == int(expected != jump)


if __name__ == '__main__':
    with TemporaryDirectory() as folder:
        check_export(Path(folder))
    check_gap(False)
    check_gap(True, expected=6)
    check_gap(True, jump=6, expected=6)
    check_gap(True, audible=False)
    check_gap(True, occupied=19.)
    print('PASS: old/new charts have the same events, active long gaps resample, silence and sustained actions can rest.')
