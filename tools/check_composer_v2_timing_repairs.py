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
from maichart.composer_v2.leading_silence import first_event_after, opening_onset
from maichart.composer_v2.onset_readout import phase_beats, phase_values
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
    mel = np.zeros((len(times), 98), dtype=np.float32)
    mel[202, -2] = 2.
    mel[202:, -1] = 2.
    audio = SimpleNamespace(mel=mel, mel_times_sec=times, duration_sec=15.)
    info = dict(verified=True, seconds=2.008, all_silent=False)
    tempo = [EventTempo(F(0), 150.)]
    first = .38
    clock = TempoClock(tempo, first)
    codec = StreamCodec.fit(['1', '1h[4:1]'])
    nominal, audible, attack = opening_onset(clock, info, audio, codec)
    assert nominal == F(4)
    assert clock.at(nominal) < info['seconds'] <= clock.at(audible)
    assert abs(clock.at(audible) - attack) <= .002
    view = codec.with_opening_onset(nominal, audible)
    floor = first_event_after(dict(info, seconds=clock.at(audible)), clock, F(30), codec)
    point = EventPoint(audible, '1h[4:1]/5')
    later = EventPoint(F(17, 4), '3')
    encoded = view.encode_points([point, later])
    assert encoded == codec.encode_points([EventPoint(nominal, point.note_text), later])
    assert view.decode_points(encoded) == [point, later]
    assert view.token_clocks(encoded) == codec.token_clocks(encoded)
    assert view.token_clocks([view.tgt_id], cursor=audible) == [float(nominal)]
    assert codec.with_opening_onset(F(0), F(1, 9)).token_clocks([view.tgt_id]) == [0.]
    assert codec.opening_onset is None

    timing = codec._time(nominal)
    for index, token in enumerate(timing):
        assert token in view.time_choices(timing[:index], floor, F(30))
    for token in view.time_choices(timing[:-1], floor, F(5)):
        assert view.beat_at_phase(4, token) >= audible
    assert timing[-1] not in view.time_choices(timing[:-1], audible, F(30))
    phases = phase_values(view)
    positions = phase_beats(np.array([4, 5]), phases, view.opening_onset)
    assert positions[0, phases == 0].item() == float(audible)
    assert positions[1, phases == 0].item() == 5.

    path = write_playable_chart(directory/'opening.txt', [point, later], tempo_changes=tempo,
                                end_beat=F(6), bpm=150., first=first, difficulty=5)
    chart = parse_event_chart_text(path.read_text(encoding='utf8'), 5)
    assert chart.first == first and chart.tempo_changes == tempo and chart.points == [point, later]
    assert clock.at(chart.points[1].beat) == clock.at(later.beat)
    audio.mel[:] = 0.
    assert opening_onset(clock, info, audio, codec) is None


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
