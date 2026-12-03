"""Regression checks for playable chart packages, including failed exports."""
import json
import wave
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from maichart.composer_v2.song_package import write_generated_chart
from maichart.event_timing import EventPoint, EventTempo
from maichart.generation.playback_grid import PlaybackGridError


def check_packages(root):
    audio = root / 'input.wav'
    with wave.open(str(audio), 'wb') as wav:
        wav.setparams((1, 2, 24000, 0, 'NONE', ''))
        wav.writeframes(bytes(4800))
    points = [EventPoint(Fraction(0), '1/2')]
    metadata = dict(tempo_changes=[EventTempo(Fraction(0), 120.)], end_beat=Fraction(4),
                    difficulty=5, explicit_taps=True)
    requested = root / 'custom' / 'draft.txt'
    chart = requested.parent / 'song_package' / 'maidata.txt'
    track = chart.with_name('track.wav')
    for _ in range(2):
        result = write_generated_chart(requested, points, package_audio=audio, **metadata)
        assert result == requested and chart.read_bytes() == result.read_bytes()
        assert track.read_bytes() == audio.read_bytes()

    old = root / 'existing'
    old.mkdir()
    output = old / 'maidata.txt'
    output.write_bytes(b'existing chart')
    stale = old / 'track.mp3'
    stale.write_bytes(b'existing audio')
    try:
        write_generated_chart(output, points, package_audio=audio, **metadata)
    except ValueError:
        assert output.read_bytes() == b'existing chart' and stale.read_bytes() == b'existing audio'
        assert not (old / 'track.wav').exists()
    else:
        raise AssertionError('A second competing track was allowed')

    # A failed 1.0.1 export must retain exact beats and leave the earlier chart alone.
    stale.unlink()
    impossible = points + [EventPoint(Fraction(1, 2147483659), '3')]
    try:
        write_generated_chart(output, impossible, package_audio=audio, **metadata)
    except PlaybackGridError:
        backup, = old.glob('*.exact-*.chart.json')
        assert json.loads(backup.read_text('utf-8'))['points'] == [p.to_dict() for p in impossible]
        assert output.read_bytes() == b'existing chart'
        assert set(old.iterdir()) == {backup, output}
    else:
        raise AssertionError('An unrepresentable chart was published')


if __name__ == '__main__':
    with TemporaryDirectory() as directory:
        check_packages(Path(directory))
    print('PASS: custom name, repeat export, conflicting track and exact timing recovery.')
