"""Exercise exact playback export and the opt-in timing resampler without model weights."""
from fractions import Fraction as F
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from maichart.composer_v2.gap_recovery import MusicGapRecovery
from maichart.composer_v2.leading_silence import first_event_after, opening_grid_adjustment
from maichart.composer_v2.probability_audit import EventProbability
from maichart.composer_v2.retry_sampling import RejectedEventTree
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


def check_opening(temperature, *, pickup=False, short=False):
    codec = StreamCodec.fit(['1'])
    floor = F(65, 16)
    fourth = codec._time(F(4))
    fifth = codec._time(F(5))
    pickup_phase = codec._time(F(33, 8))[-1]
    sampler = EventSampler.__new__(EventSampler)
    sampler.codec = codec
    sampler.song = SimpleNamespace(first_event_after=floor)
    sampler.temperature = temperature
    sampler.top_p = .9
    sampler.generator = torch.Generator().manual_seed(20261203)
    sampler.max_tokens = 100
    sampler.retry_stats = {}
    sampler._retry_tree = RejectedEventTree()
    sampler._retry_base = []
    sampler._retry_condition = True
    sampler._probability = EventProbability()
    sampler._rewind = lambda target: None
    sampler.proposal_scope = {'target_prefix_length': 0}

    def logits(time):
        row = torch.full((len(codec.tokens),), -40.)
        if not time:
            row[codec.at_id] = 10.
        elif time == [codec.at_id]:
            row[fourth[1]] = 10.
            row[fifth[1]] = 5.
        elif time == fourth[:-1]:
            row[fourth[-1]] = 5. if pickup else 10.
            row[pickup_phase] = 10. if pickup else 5.
        elif time[-1] == codec.phase_id:
            row[fifth[-1]] = 10.
        else:
            row[codec.phase_id] = 10.
        return row

    sampler._logits = logits
    # 40..49 share the first digit with beat 4. A retry must carry the
    # suppressed branch's probability back past that shared digit.
    timing = sampler._sample_time([], floor, F(9, 2) if short else F(60), None, None)
    assert sampler._time_beat(timing) == (F(33, 8) if pickup or short else F(5))
    assert sampler.retry_stats.get('opening_silence_replans', 0) == int(not pickup and not short)
    assert sampler._probability.tokens == timing


def check_detected_opening_clock(directory):
    times = np.arange(1500) / 100
    flux = np.zeros_like(times)
    flux[202] = 2.
    # The decoded MP3 begins after the intended pulse. An independent beat
    # fit still puts the entrance on the whole beat, without translating it
    # to the exact first nonzero sample.
    info = dict(verified=True, seconds=2.008163, all_silent=False)
    tempo = [EventTempo(F(0), 150.)]
    def adjust(first, track=.394, values=flux):
        return opening_grid_adjustment(first, 150., info, (times, values), tracked_first=track)

    corrected = adjust(.38)
    assert corrected['beat'] == 4 and corrected['first'] == .394
    clock = TempoClock(tempo, corrected['first'])
    origin_clock = TempoClock(tempo, -.002)
    zero_pad = dict(verified=True, seconds=0., all_silent=False)
    assert first_event_after(zero_pad, origin_clock, F(30), StreamCodec.fit(['1'])) >= 0
    assert abs(clock.at(4) - 1.994) < 1e-10
    points = [EventPoint(F(4), '1h[4:1]/5'), EventPoint(F(17, 4), '3')]
    codec = StreamCodec.fit(['1', '1h[4:1]'])
    assert first_event_after(info, clock, F(30), codec) >= 4
    floor = first_event_after(info, clock, F(30), codec, envelope=(times, flux))
    assert floor == 3 + codec._phase_order[-1]
    time = codec._time(F(4))
    for index, token in enumerate(time):
        assert token in codec.time_choices(time[:index], floor, F(30))
    assert codec.decode_points(codec.encode_points(points)) == points
    path = write_playable_chart(directory/'opening.txt', points, tempo_changes=tempo,
                                end_beat=F(6), bpm=150., first=corrected['first'], difficulty=5)
    chart = parse_event_chart_text(path.read_text(encoding='utf8'), 5)
    assert chart.first == corrected['first'] and chart.tempo_changes == tempo and chart.points == points
    assert abs(clock.at(chart.points[1].beat) - clock.at(4) - .1) < 1e-12
    for first, tracked in ((.32, .394), (.42, .394), (.38, .420), (.38, .382), (.38, None)):
        assert adjust(first, track=tracked) is None
    assert adjust(.38, values=np.zeros_like(flux)) is None
    assert first_event_after(info, clock, F(30), codec, envelope=(times, np.zeros_like(flux))) >= 4
    assert first_event_after(info, TempoClock(tempo, .38), F(30), codec, envelope=(times, flux)) >= 4
    assert first_event_after(info, TempoClock(tempo, .396), F(30), codec, envelope=(times, flux)) < 4
    assert first_event_after(info, TempoClock(tempo, 3.), F(30), codec, envelope=(times, flux)) == -1


def check_active_opening_gap():
    clock = TempoClock([EventTempo(F(0), 120.)])
    times = np.arange(3000) / 100
    mel = np.ones((len(times), 98), dtype=np.float32)
    mel[:200] = 0.
    recovery = MusicGapRecovery(SimpleNamespace(clock=clock, audio=SimpleNamespace(
        duration_sec=30., mel_times_sec=times, mel=mel,
    )))
    assert recovery.window(F(-1), F(8), F(60), 0.) is None
    bounds = recovery.window(F(-1), F(40), F(60), 0.)
    assert bounds is not None
    assert 1.99 < clock.at(bounds[0]) < 2.0
    recovery.record(F(-1), F(40), bounds, F(60))
    assert recovery.corrections[0]['after_sec'] == 0.
    recovery.set_curve({'points': [dict(time_sec=0., event_rate=0.), dict(time_sec=30., event_rate=0.)]})
    assert recovery.window(F(-1), F(40), F(60), 0.) is None


if __name__ == '__main__':
    from maichart.composer_v2.tempo import _bar_supports_audio_zero
    period = 60. / 180
    bars = -.002 + np.arange(4, 104, 4) * period
    assert _bar_supports_audio_zero(period, bars)
    assert not _bar_supports_audio_zero(period, bars + period)
    assert not _bar_supports_audio_zero(period, bars[:2])
    with TemporaryDirectory() as folder:
        check_export(Path(folder))
        check_detected_opening_clock(Path(folder))
    check_gap(False)
    check_gap(True, expected=6)
    check_gap(True, jump=6, expected=6)
    check_gap(True, audible=False)
    check_gap(True, occupied=19.)
    for temperature in (0., .9):
        check_opening(temperature)
        check_opening(temperature, pickup=True)
        check_opening(temperature, short=True)
    check_active_opening_gap()
    print('PASS: exact playback export, verified opening clock, and gap recovery.')
