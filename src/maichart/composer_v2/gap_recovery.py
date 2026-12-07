"""Optional resampling when an actual timing proposal skips active music."""
from bisect import bisect_right
from fractions import Fraction

import numpy as np


class MusicGapRecovery:
    def __init__(self, song):
        self.clock = song.clock
        self.duration = song.audio.duration_sec
        self.corrections = []
        self.curve = None
        # Half-second bins must contain both audible energy and changes in the
        # spectrum. A held tone, a fade to silence or isolated clicks can rest.
        mel = song.audio.mel
        times = song.audio.mel_times_sec
        flux, energy = mel[:, -2], mel[:, -1]
        energy_floor = max(.05, float(np.quantile(energy, .75)) - 2.)
        flux_floor = max(.015, float(np.quantile(flux, .75)) * .45)
        edges = np.arange(0., self.duration + .5, .5)
        indices = np.searchsorted(times, edges)
        runs = []
        for i, (a, b) in enumerate(zip(indices, indices[1:])):
            if b <= a or np.mean(energy[a:b] >= energy_floor) < .65 or np.mean(flux[a:b] >= flux_floor) < .25:
                continue
            if runs and runs[-1][1] == edges[i]:
                runs[-1][1] = edges[i+1]
            else:
                runs.append([edges[i], edges[i+1]])
        self.runs = [run for run in runs if run[1] - run[0] >= 2.25]
        self.ends = [end for _, end in self.runs]

    def set_curve(self, profile):
        points = profile['points']
        times = np.asarray([0., *(p['time_sec'] for p in points), self.duration])
        rates = np.asarray([points[0]['event_rate'], *(p['event_rate'] for p in points), points[-1]['event_rate']])
        integral = np.r_[0., np.cumsum(np.diff(times)*(rates[1:]+rates[:-1])*.5)]
        self.curve = times, rates, integral

    def _expected_onsets(self, second):
        times, rates, integral = self.curve
        i = min(len(times)-2, bisect_right(times, second)-1)
        rate = np.interp(second, times, rates)
        return integral[i] + (second-times[i])*(rates[i]+rate)*.5

    def _beat(self, second):
        i = max(0, bisect_right(self.clock.seconds, second) - 1)
        return self.clock.beats[i] + Fraction(str((second - self.clock.seconds[i]) * self.clock.bpms[i] / 60.))

    def window(self, after, proposed, end, occupied_until):
        onset = max(0., self.clock.at(after)) if after >= 0 else 0.
        covered = max(onset, occupied_until)
        stop = min(self.duration, self.clock.at(proposed if proposed is not None else end))
        span = min(4., max(2.25, 8 * 60. / self.clock.bpm(max(0, after))))
        if stop - covered <= span:
            return None
        for i in range(bisect_right(self.ends, covered), len(self.runs)):
            left, right = self.runs[i]
            start = max(covered, left)
            deadline = start + span
            if self.curve is not None:
                # Audible music can still be an authored rest. Look further
                # into this run if the predicted density picks up again.
                while deadline < stop and deadline <= right and deadline < self.duration - 2.:
                    if self._expected_onsets(deadline) - self._expected_onsets(start) >= 1.:
                        break
                    start += .5
                    deadline = start + span
            if deadline >= stop:
                break
            if deadline <= right and deadline < self.duration - 2.:
                # Following a quiet bridge or a long Hold, resample where the
                # music resumes. Apply the same activity and density checks
                # before the first event, where there is no previous onset.
                lower = max(after, self._beat(start) - Fraction(1, 192)) if start > onset + .5 else after
                return lower, min(end, self._beat(deadline))
        return None

    def record(self, after, proposed, bounds, end):
        stop = min(self.duration, self.clock.at(proposed if proposed is not None else end))
        self.corrections.append(dict(after=str(after), proposed=str(proposed) if proposed is not None else 'EOS',
            after_sec=round(max(0., self.clock.at(after)),3) if after >= 0 else 0., proposed_sec=round(stop,3),
            retry_after=str(bounds[0]), retry_before=str(bounds[1]),
            retry_after_sec=round(max(0., self.clock.at(bounds[0])),3) if bounds[0] >= 0 else 0.,
            retry_before_sec=round(self.clock.at(bounds[1]),3)))
