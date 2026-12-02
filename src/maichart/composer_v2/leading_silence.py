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
