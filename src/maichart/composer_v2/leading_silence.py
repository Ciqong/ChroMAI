"""Recognize digital padding without assigning a loudness threshold to music."""
from bisect import bisect_left
from fractions import Fraction
import math

import numpy as np


def inspect_pcm(path):
    """Stop at the first nonzero sample in any channel, including MP3 pre-echo."""
    import soundfile as sf
    try:
        with sf.SoundFile(path) as source:
            frames = 0
            while True:
                block = source.read(8192, dtype='float64', always_2d=True)
                if not len(block):
                    break
                active = np.flatnonzero(np.any(block != 0., axis=1))
                if len(active):
                    frames += int(active[0])
                    break
                frames += len(block)
            return dict(policy='digital_zero_pcm_v1', verified=True, frames=frames,
                        sample_rate=source.samplerate, seconds=frames/source.samplerate,
                        all_silent=bool(frames and not len(block)))
    except (OSError, sf.LibsndfileError):
        # Some feature banks use an alternate decoder. Absence of multichannel
        # PCM evidence cannot establish silence (stereo cancellation matters).
        return dict(policy='digital_zero_pcm_v1', verified=False, seconds=0., all_silent=False)


def first_event_after(info, clock, end, codec):
    """Exclusive beat bound. The first sounding sample itself stays legal."""
    if info.get('all_silent'):
        return end
    seconds = info.get('seconds', 0.)
    if not info.get('verified') or not seconds or seconds <= clock.seconds[0]:
        return Fraction(-1)
    phases = codec._phase_order
    if not phases:
        return end
    def at_slot(i):
        integer, phase = divmod(i, len(phases))
        return integer + phases[phase]
    # time_choices is exclusive. Pick the preceding vocabulary position on the
    # same tempo clock as export, keeping equality to floating-point precision.
    slots = range(math.ceil(end)*len(phases))
    start = bisect_left(slots, math.nextafter(seconds, -math.inf), key=lambda i: clock.at(at_slot(i)))
    return at_slot(start-1) if start else Fraction(-1)


def opening_attack(info, audio):
    """Locate a distinct entrance just after verified digital padding."""
    if not info.get('verified') or info.get('all_silent') or info.get('seconds', 0.) <= 0.:
        return None
    times = audio.mel_times_sec
    start = info['seconds']
    lo, hi = np.searchsorted(times, [start, start + .10])
    lo = max(1, lo)
    if hi <= lo:
        return None
    features = audio.mel[lo-1:hi, -2:]
    flux = features[1:, 0]
    rise = np.diff(features[:, 1]).clip(0.)
    # Require a sudden rise in both energy and spectrum. Average the adjacent
    # high-evidence frames because the analysis windows straddle a transient.
    weight = np.sqrt(flux.clip(0.) * rise)
    peak = int(weight.argmax())
    if weight[peak] < .35:
        return None
    left, right = max(0, peak - 1), min(len(weight), peak + 2)
    return float(np.average(times[lo+left:lo+right], weights=weight[left:right]))


def opening_onset(clock, info, audio, codec):
    """Find a playable position for a clipped opening pulse on a constant clock."""
    if len(clock.beats) != 1:
        return None
    attack = opening_attack(info, audio)
    if attack is None:
        return None
    period = 60. / clock.bpms[0]
    beat = Fraction(round((attack - clock.seconds[0]) / period))
    if beat < 0 or Fraction(0) not in codec._phase_order:
        return None
    nominal = clock.at(beat)
    delta = attack - nominal
    if not nominal < info['seconds'] <= attack or not 0. < delta <= min(.065, period / 5):
        return None
    candidates = []
    for phase in codec._phase_order:
        seconds = clock.at(beat + phase)
        if seconds > attack + .002:
            break
        if info['seconds'] <= seconds < audio.duration_sec and abs(seconds - attack) <= .002:
            candidates.append((phase.denominator, abs(seconds - attack), beat + phase))
    if not candidates:
        return None
    _, _, aligned = min(candidates)
    return beat, aligned, attack
