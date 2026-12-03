"""Causal token masks backed by the active event guard and its exact prefix."""
from fractions import Fraction

from maichart.event_timing import EventPoint, seconds_at_beat
from .codec import render_atom


class ProvenTokenGuard:
    def __init__(self, guard, codec, check_window, counters):
        self.guard = guard
        self.codec = codec
        self.check_window = check_window
        self.counters = counters
        self.checked = {}
        self.cooldowns = {}
        self.holds = {}
        self.whole_beats = {}

    def filter_last_tap(self, allowed, atom, beat, completed):
        """Prove a pad impossible only if every fixed-size Tap spelling fails."""
        if beat not in self.holds:
            self.holds[beat] = self.guard.active_button_holds(beat)
        held = self.holds[beat]
        if not held:
            return allowed
        kept = []
        for token in allowed:
            name = self.codec.tokens[token]
            if (name.startswith('P:') and name[2:] in held
                    and not self._tap_has_completion((*atom,token), beat, completed)):
                self.counters['proven_pad_vetoes']=self.counters.get('proven_pad_vetoes',0)+1
            else:
                kept.append(token)
        return tuple(kept)

    def _tap_has_completion(self, prefix, beat, completed):
        pending=[prefix]
        for _ in range(16):
            if not pending:
                return False
            current=pending.pop()
            if current[-1]==self.codec.end_note_id:
                text=render_atom([self.codec.tokens[t] for t in current])
                if self.transition(beat, (*completed,text)) is not None:
                    return True
            else:
                pending.extend((*current,t) for t in self.codec.allowed_atom_next(current)
                               if not self.codec.tokens[t].startswith('P:'))
        return bool(pending)  # Unexamined continuations stay legal.

    def transition(self, beat, atoms):
        key = (beat, tuple(atoms))
        if key not in self.checked:
            point = EventPoint(beat, '/'.join(atoms))
            trial, _ = self.check_window(self.guard, [point])
            if len(self.checked) >= 32:
                self.checked.clear()
            self.checked[key] = trial
            self.counters['preclose_checks'] = self.counters.get('preclose_checks', 0) + 1
            if trial is None:
                self.counters['preclose_vetoes'] = self.counters.get('preclose_vetoes', 0) + 1
        return self.checked[key]

    def filter_time_choices(self, allowed, prefix, after, end):
        if self.codec.phase_id not in prefix:
            return allowed
        split = prefix.index(self.codec.phase_id)
        whole = int(''.join(self.codec.digits[t] for t in prefix[1:split]))
        if whole not in self.whole_beats:
            self.whole_beats[whole] = (seconds_at_beat(whole,self.guard.tempo,self.guard.first) >= 0 and
                seconds_at_beat(whole+1,self.guard.tempo,self.guard.first) <= self.guard.audio_end+1e-8)
        if self.whole_beats[whole]:
            return allowed
        return tuple(t for t in allowed if 0 <= seconds_at_beat(self.codec.beat_at_phase(whole,t), self.guard.tempo,
                          self.guard.first) <= self.guard.audio_end + 1e-8)

    def filter_atom_start_choices(self, allowed, beat, completed):
        close = self.codec.event_end_id
        if close in allowed and self.transition(beat, completed) is None:
            return tuple(t for t in allowed if t != close)
        return allowed

    def filter_atom_next_choices(self, allowed, atom, beat, completed, *, rejected_closures):
        tokens = self.codec.tokens
        kind = tokens[atom[0]]
        # Slide heads can be suppressed, and their later positions are path
        # endpoints. Connected Touch groups need the completed event to judge.
        if kind in ('N:tap','N:hold','N:touch','N:touch_hold') and self.guard.min_same_head_sec > 0:
            if beat not in self.cooldowns:
                self.cooldowns[beat] = self.guard.cooldown_heads(beat)
            blocked = self.cooldowns[beat]
            if blocked:
                allowed = tuple(t for t in allowed if not (tokens[t].startswith('P:') and tokens[t][2:] in blocked))
        # Once a grid Hold duration closes, adding other notes cannot make
        # that Hold finish before audio end. Unfinished fractions stay viable.
        close = self.codec.ids['[END_DURATION]']
        if kind in ('N:hold','N:touch_hold') and close in allowed and self.codec.ids['D:B'] in atom:
            at = atom.index(self.codec.ids['D:B'])
            beats = Fraction(''.join(tokens[t][2:] for t in atom[at+1:]))
            second = seconds_at_beat(beat,self.guard.tempo,self.guard.first)
            bpm = next(t.bpm for t in reversed(self.guard.tempo) if t.beat <= beat)
            if second+float(beats)*60./bpm > self.guard.audio_end+1e-8:
                allowed = tuple(t for t in allowed if t!=close)
                rejected_closures.append(close)
        return allowed
