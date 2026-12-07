"""Exercise the opt-in early mask against native decisions, on CPU."""
from dataclasses import replace
from fractions import Fraction

from maichart.composer_v2.generate import _check_window, _new_guard
from maichart.composer_v2.proven_guard import ProvenTokenGuard
from maichart.composer_v2.stream_codec import StreamCodec
from maichart.event_timing import EventPoint, EventTempo


def main():
    tempo = [EventTempo(Fraction(0), 120.)]
    codec = StreamCodec.fit(['1', '1b', 'B1', '7h[4:4]', '1-6[4:1]'])
    choices = tuple(codec.ids[f'P:{i}'] for i in range(1, 9))
    seven = codec.ids['P:7']
    atom = [codec.ids['N:tap']]
    guard = _new_guard(tempo, 0., 8.)
    guard.commit(EventPoint(Fraction(0), '7h[4:4]'))
    for mode in ('enforce', 'report'):
        modes = {**guard.config.conflict_kind_modes, 'Overlap': mode}
        guard.config = replace(guard.config, conflict_kind_modes=modes)
        mask = ProvenTokenGuard(guard, codec, _check_window, {})
        allowed = mask.filter_last_tap(choices, atom, Fraction(1), ())
        fits = any(_check_window(guard, [EventPoint(Fraction(1), text)])[0] is not None for text in ('7', '7b'))
        assert (seven in allowed) == fits == (mode == 'report')
        assert codec.ids['P:8'] in allowed
        assert seven in mask.filter_last_tap(choices, atom, Fraction(4), ())
    guard.min_same_head_sec = .1
    mask = ProvenTokenGuard(guard, codec, _check_window, {})
    assert seven not in mask.filter_atom_next_choices(choices, atom, Fraction(1,10), (), rejected_closures=[])
    path = [codec.ids['N:slide'], codec.ids['P:1']]
    assert seven in mask.filter_atom_next_choices(choices, path, Fraction(1,10), (), rejected_closures=[])
    duration = [codec.ids[t] for t in ('N:hold','P:7','S:h','D:B','V:4')]
    close = codec.ids['[END_DURATION]']
    slash = codec.ids['V:/']
    restart = []
    assert mask.filter_atom_next_choices((close, slash), duration, Fraction(15), (),
                                         rejected_closures=restart) == (slash,)
    assert restart == [close]
    print('Verified native enforcement/report, Hold release, cooldown, Slide endpoints and duration alternatives.')


if __name__ == '__main__':
    main()
