"""Sustain source beats for a mutable generation prefix."""
from bisect import bisect_right
from fractions import Fraction
import math

from maichart.generation.event_compile import exact_divisions
from maichart.generation.muri.parser import parse_markers


class PrefixSustains:
    def __init__(self, clock):
        self.clock = clock
        self.points = []
        self.seconds = []
        self.sustains = []

    def _advance(self, beat, second, target):
        # Use the same individual float additions as MiaCode. Computing the
        # onset by a single subtraction changes exact release-edge decisions.
        clock = self.clock
        i = bisect_right(clock.beats, beat) - 1
        while beat < target:
            boundary = min(target, (beat // 4 + 1) * 4)
            if i + 1 < len(clock.beats):
                boundary = min(boundary, clock.beats[i+1])
            for _, division in exact_divisions(beat, boundary):
                second += 240.0 / (clock.bpms[i] * division)
            beat = boundary
            if i + 1 < len(clock.beats) and beat == clock.beats[i+1]:
                i += 1
        return second, clock.bpm(target)

    def update(self, points):
        keep = 0
        for (beat, text), point in zip(self.points, points):
            if beat != point.beat or text != point.note_text:
                break
            keep += 1
        if keep < len(self.points):
            del self.points[keep:]
            del self.seconds[keep:]
            while self.sustains and self.sustains[-1][0] >= keep:
                self.sustains.pop()
        beat = self.points[-1][0] if keep else Fraction(0)
        second = self.seconds[-1] if keep else float(self.clock.seconds[0])
        for i in range(keep, len(points)):
            point = points[i]
            if point.beat < 0 or (i and point.beat == beat):
                raise ValueError('Generation prefix needs unique, nonnegative event beats')
            if point.beat < beat:
                # The exact compiler also orders one-off callers' event lists.
                return self.update(sorted(points, key=lambda item: item.beat))
            second, bpm = self._advance(beat, second, point.beat)
            beat = point.beat
            text = point.note_text
            if not all(ch in '12345678' for ch in text):
                markers, errors, _ = parse_markers(f'({bpm}){text},', first=second)
                if errors:
                    raise ValueError(f"MiaCode sustain input contains unsupported notes: {errors[0]['message']}")
                ends = [m['end_second'] for m in markers if m['type'] in ('hold','touch_hold','slide','wifi')]
                if ends:
                    self.sustains.append((i, beat, second, max(ends)))
            self.points.append((beat, text))
            self.seconds.append(second)

    def active(self, beat):
        second = self.clock.at(beat)
        bucket = math.floor(second)
        return {source for _, source, onset, end in self.sustains
                if source <= beat and end > second and math.floor(onset - 1e-9) <= bucket}
