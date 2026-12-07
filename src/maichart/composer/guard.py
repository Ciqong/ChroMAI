"""Transactional checks of new events using the existing MiaCode judge."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from copy import deepcopy
import math
from collections import Counter

from maichart.event_timing import seconds_at_beat,EventPoint
from maichart.generation.muri.parser import parse_markers
from maichart.generation.post_process import PostProcessConfig, detect_chart_conflicts
from .events import event_metadata
from maichart.notes import parse_timing_point_notes
from maichart.timing import RawTimingPoint

_EPS = 1e-9


def enforced_native_hard_conflict(issue, *, intercept_tap_on_slide=False, intercept_slide_head_tap=False):
    """Recognize enforced runtime findings and exact static pad occupancy.

    Static Overlap checks an identical physical pad during another note's
    lifetime. Other static geometric references keep their existing report
    semantics; Touch circles intersecting is not a MultiTouch prohibition.
    """
    if issue.severity!='hard' or issue.action!='enforce':return False
    evidence=issue.evidence
    return (evidence.startswith('miacode_runtime:')
        or (evidence.startswith('miacode_static:') and issue.conflict_type=='miacode_Overlap'
            and _static_held_head_overlap(issue.notes))
        or (intercept_tap_on_slide and issue.conflict_type=='miacode_TapOnSlide')
        or (intercept_slide_head_tap and issue.conflict_type=='miacode_SlideHeadTap'))


def _static_held_head_overlap(notes):
    """A real sustained head shares its own physical pad with a new onset.

    Native static references also include near Tap/Tap pairs and merge a
    button with its A-ring sensor. Those are broader than this guard's open
    layout/head-cooldown contract. Keep their previous runtime-only handling.
    """
    def pad(note):
        value=str(getattr(note,'button',''))
        return 'C' if value.startswith('C') and value[1:].isdigit() else value
    for held in notes:
        if getattr(held,'note_type',None) not in ('hold','touch_hold'):continue
        duration=float(getattr(held,'duration',0.) or 0.)
        if duration<=_EPS:continue
        start=float(held.time);finish=start+duration;head=pad(held)
        if not head:continue
        for other in notes:
            if other is held or pad(other)!=head:continue
            second=float(other.time)
            if start-_EPS<=second<finish-_EPS:return True
    return False


@lru_cache(maxsize=16384)
def _event_syntax_error(text):
    """Match the strict exporter's onset contract before native judging.

    The native runtime permits some repeated Touch markers. The exported
    chart parser rejects them, including Tap/TouchHold mixtures on one pad.
    Parse complete notes so multi-branch Slides still have just one head.
    """
    parsed=parse_timing_point_notes(RawTimingPoint(index=0,raw=text,note_text=text,
        beat=Fraction(0),tick=0,time_sec=0.,division=4,bpm=120.))
    if parsed.unknown_tokens or not parsed.notes:return 'unsupported_or_empty_event'
    heads=Counter(str(note.position) for note in parsed.notes)
    return 'duplicate_event_head' if any(count>1 for count in heads.values()) else None


def first_rejected_prefix(guard,beat,atoms,*,protect_reported_hard=False):
    """Localize a rejected combination before excluding future proposals.

    Called only after the full event was rejected. Check at most S-1 shorter
    prefixes; the first bad prefix also catches an illegal first atom. These
    diagnostic checks do not inflate primary proposal/rejection statistics.
    """
    original_reason=guard.last_reason
    counts={name:getattr(guard,name) for name in ('checks','rejections') if hasattr(guard,name)}
    reasons=guard.reason_counts.copy() if hasattr(guard,'reason_counts') else None
    probes=0
    try:
        for length in range(1,len(atoms)):
            probes+=1
            if not guard.accepts(EventPoint(beat,'/'.join(atoms[:length])),protect_reported_hard=protect_reported_hard):
                return tuple(atoms[:length])
        guard.last_reason=original_reason
        return tuple(atoms)
    finally:
        for name,value in counts.items():setattr(guard,name,value)
        if reasons is not None:
            guard.reason_counts.clear();guard.reason_counts.update(reasons)
        guard.retry_prefix_checks=getattr(guard,'retry_prefix_checks',0)+probes


@lru_cache(maxsize=2048)
def _cached_markers(text, bpm):
    # Pure shared cache: keys never retain a guard or its chart prefix.
    markers, errors, _ = parse_markers(f'({bpm}){{4}}{text},', first=0.)
    return markers, errors


def _copy_markers(text, bpm):
    # External callers can edit nested parser dictionaries.
    return deepcopy(_cached_markers(text, bpm))


class EventGuard:
    _markers = staticmethod(_copy_markers)

    def __init__(self, tempo, first, audio_end, *, min_same_head_sec=.05, intercept_tap_on_slide=False, intercept_slide_head_tap=False, touch_reachability_policy='off', touch_cohold_radius=180.0, touch_layout_policy='legacy_two_heads', physical_policy='legacy'):
        if physical_policy == 'legacy_report_v1':
            physical_policy = 'legacy'
        if physical_policy not in {'legacy','runtime_hard_v2'}:
            raise ValueError('unknown physical_policy')
        self.physical_policy=physical_policy
        min_same_head_sec = float(min_same_head_sec)
        if not math.isfinite(min_same_head_sec) or not 0. <= min_same_head_sec <= .2:
            raise ValueError('min_same_head_sec must be finite and between 0 and 0.2 seconds')
        if touch_layout_policy not in {'open','legacy_two_heads'}:
            raise ValueError('unknown touch_layout_policy')
        self.touch_layout_policy=touch_layout_policy
        self.tempo, self.first, self.audio_end = tempo, first, float(audio_end)
        self.min_same_head_sec = min_same_head_sec
        self.intercept_tap_on_slide = bool(intercept_tap_on_slide)
        self.intercept_slide_head_tap = bool(intercept_slide_head_tap)
        self.prefix = []
        self.checks = self.rejections = 0
        self.reason_counts = Counter()
        self.last_head_seconds = {}
        self.config = PostProcessConfig(enable_conflict_detection=True, detect_soft_conflicts=True,
            conflict_engine='miacode',
            touch_reachability_policy=touch_reachability_policy,
            touch_cohold_radius=float(touch_cohold_radius),
            conflict_kind_modes={'MultiTouch':'enforce',
                'TapOnSlide':'enforce' if self.intercept_tap_on_slide else 'report',
                'Overlap':'enforce',
                'SlideHeadTap':'enforce' if self.intercept_slide_head_tap else 'report',
                'SlideTooFast':'report'})
        self.last_reason = None
        self._before_cache = None
        self.last_conflicts = []
        self.failure_conflicts = []
        self.failure_trials = []
        if physical_policy=='runtime_hard_v2':
            self.config.conflict_kind_modes['SlideTooFast']='enforce'

    def enforced(self, issue):
        return enforced_native_hard_conflict(
            issue,
            intercept_tap_on_slide=self.intercept_tap_on_slide,
            intercept_slide_head_tap=self.intercept_slide_head_tap,
        )

    def interaction_start(self,second,rows=None):
        """Keep the input history of every action still judged by the runtime.

        A long waiting/tracing Slide can depend on earlier intervening taps,
        even when those taps have already ended. Keeping only its own head and
        the latest 300 ms resets the native judge's accumulated path state.
        """
        cutoff=float(second)-.3
        if self.physical_policy=='runtime_hard_v2':
            for _,onset,finish,sustained in (self.prefix if rows is None else rows):
                if sustained and finish>=float(second)-.3:
                    cutoff=min(cutoff,onset-.3)
        return cutoff

    def _lifetime(self, point):
        second = float(seconds_at_beat(point.beat, self.tempo, self.first))
        bpm = next(t.bpm for t in reversed(self.tempo) if t.beat <= point.beat)
        # Read only; unlike _markers(), this internal query never gives a
        # caller access to any mutable marker from the parser cache.
        reader = self._markers
        markers, errors = (_cached_markers(point.note_text, bpm) if reader is _copy_markers
                           else reader(point.note_text, bpm))
        # Explicit timing brackets are measured by the existing parser.
        end = max((float(m.get('end_second', 0.)) for m in markers), default=0.) + second
        # Zero-duration Hold/TouchHold is an accepted source dialect. It has
        # an onset like Tap/Touch, but no sustained occupancy. Keep its spelling
        # for model history and let the native judge check ordinary conflicts.
        sustained = any(m['type'] in {'hold','touch_hold','slide','wifi'}
                        and float(m.get('end_second', 0.)) > _EPS for m in markers)
        return second, max(second, end), sustained, deepcopy(errors) if errors else []

    def cooldown_heads(self, beat):
        """Actual onset labels that would fail the repeated-head check at beat."""
        if self.min_same_head_sec <= 0. or not self.last_head_seconds:
            return frozenset()
        second = float(seconds_at_beat(beat, self.tempo, self.first))
        blocked = {pad for pad, prior in self.last_head_seconds.items()
                   if second - prior < self.min_same_head_sec - _EPS}
        if self.touch_layout_policy == 'legacy_two_heads':
            # Numbered buttons and their A sensors share one ledger entry.
            return frozenset(pad for pad in blocked if not pad.isdigit()) | frozenset(
                pad[1:] for pad in blocked if pad.startswith('A') and pad[1:].isdigit())
        return frozenset(blocked)

    def active_button_holds(self, beat):
        """Candidate pads for an exact overlap probe, never a rejection by itself.

        A committed chord's lifetime can be longer than an individual Hold.
        Read each marker's own end and apply the static guard's release boundary.
        """
        second = float(seconds_at_beat(beat, self.tempo, self.first))
        pads = set()
        for point, onset, finish, sustained in self.prefix:
            if not sustained or not onset-_EPS <= second < finish-_EPS:
                continue
            bpm = next(t.bpm for t in reversed(self.tempo) if t.beat <= point.beat)
            markers, errors = self._markers(point.note_text, bpm)
            if errors:
                continue
            for marker in markers:
                if marker['type'] != 'hold' or marker.get('is_mine') or marker.get('track_mine'):
                    continue
                start = onset + float(marker['second'])
                end = onset + float(marker['end_second'])
                lane = marker.get('lane')
                if end-start > _EPS and start-_EPS <= second < end-_EPS and lane in range(1,9):
                    pads.add(str(lane))
        return frozenset(pads)

    def accepts(self, point, *, protect_reported_hard=False):
        self.last_proposal=point
        self.last_conflicts=[]
        syntax_error=_event_syntax_error(point.note_text)
        if syntax_error:
            self._reject(syntax_error)
            return False
        second, end, sustained, errors = self._lifetime(point)
        self.last_reason = None
        if errors or second<0. or point.beat<0 or end > self.audio_end + 1e-8:
            self._reject('parse_or_action_past_audio_end')
            return False
        if self.min_same_head_sec > 0.:
            # Check only actual onset heads. Parsed EventMetadata deduplicates
            # shared Slide branches, and deliberately excludes Slide endpoints.
            for head in event_metadata(point.note_text).heads:
                pad = f'A{head}' if self.touch_layout_policy=='legacy_two_heads' and str(head).isdigit() else str(head)
                prior = self.last_head_seconds.get(pad)
                if prior is not None and second - prior < self.min_same_head_sec - _EPS:
                    self._reject('repeated_head_too_soon')
                    return False
        cutoff=self.interaction_start(second)
        active = [(p, t, finish, sustain) for p, t, finish, sustain in self.prefix
                  if finish >= cutoff or t >= cutoff]
        # A first event can itself contain duplicate heads or impossible
        # simultaneous actions. Taps in the recent prefix also require the
        # same native transaction as events containing sustained actions.
        context = [row[0] for row in active]
        self.checks += 1
        after = detect_chart_conflicts(context + [point], self.tempo, self.first, self.config)
        self.last_conflicts = [issue for issue in after.conflicts_detected if self.enforced(issue)]
        self.failure_conflicts=(self.failure_conflicts+self.last_conflicts)[-64:]
        if self.last_conflicts:
            self.failure_trials=(self.failure_trials+[(point,list(self.last_conflicts))])[-8:]
        needs_baseline = self.last_conflicts or (protect_reported_hard and any(
            issue.severity == 'hard' for issue in after.conflicts_detected))
        if needs_baseline:
            def keys(issues):
                return frozenset((issue.conflict_type, round(issue.time, 6),
                    tuple((str(n.beat), n.raw) for n in issue.notes))
                    for issue in issues if issue.severity == 'hard')
            # An empty set of candidate findings can never add a conflict,
            # regardless of the prefix. Replay the prefix only for a finding.
            key = (tuple((p.beat, p.note_text) for p in context),
                   tuple((t.beat, t.bpm) for t in self.tempo), self.first,
                   repr(self.config), self.intercept_tap_on_slide, self.intercept_slide_head_tap)
            if self._before_cache is None or self._before_cache[0] != key:
                before = detect_chart_conflicts(context, self.tempo, self.first, self.config) if context else None
                issues = before.conflicts_detected if before else ()
                self._before_cache = (key, keys(i for i in issues if self.enforced(i)), keys(issues))
            _, before_enforced, before_all = self._before_cache
            # Only guided proposals protect additional report-only findings.
            if protect_reported_hard and keys(after.conflicts_detected) - before_all:
                self._reject('guided_proposal_new_reported_hard_conflict')
                return False
            new_enforced = bool(keys(self.last_conflicts) - before_enforced)
        else:
            new_enforced = False
        if after.coverage.get('parse_errors') or new_enforced:
            self._reject('new_miacode_runtime_hard_conflict')
            return False
        return True

    def _reject(self, reason):
        self.last_reason = reason
        self.rejections += 1
        self.reason_counts[reason] += 1

    def commit(self, point):
        self._before_cache = None
        second, end, sustained, _ = self._lifetime(point)
        cutoff=self.interaction_start(second)
        self.prefix = [row for row in self.prefix if row[2] >= cutoff or row[1] >= cutoff]
        self.prefix.append((point, second, end, sustained))
        for head in event_metadata(point.note_text).heads:
            pad = f'A{head}' if self.touch_layout_policy=='legacy_two_heads' and str(head).isdigit() else str(head)
            self.last_head_seconds[pad] = second
