"""Budgeted whole-draft review with atomic, replay-checked replacements."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import hashlib
import re

from maichart.composer.guard import _event_syntax_error
from maichart.composer_v2.codec import atom_components, explicit_note_atoms
from maichart.composer_v2.hand_assignment import analyze
from maichart.composer_v2.hand_flow import build_motion_stream
from maichart.composer_v2.phrase_search import timing_evidence
from maichart.event_timing import EventPoint


SEVERE_EDGE = 2.1
PULSE = re.compile(r'([1-8])([bx]*)\Z')


def _version(points):
    digest = hashlib.sha256()
    for point in points:
        digest.update(f'{point.beat}\0{point.note_text}\n'.encode())
    return digest.hexdigest()


def _native_replay(points, new_guard, baseline=None, *, snapshots=None, original=()):
    # Snapshot only the original draft. Later edits may share less of it;
    # compare actual events and the allowed conflicts before restoring a guard.
    offset = 0
    guard = None
    conflicts = {}
    if baseline is not None and snapshots:
        common = 0
        for current, prior in zip(points, original):
            if (current.beat, current.note_text) != prior:
                break
            common += 1
        offset = max((i for i in snapshots if i <= common), default=0)
        if offset:
            saved, existing = snapshots[offset]
            if existing.keys() <= baseline.keys():
                guard, conflicts = deepcopy(saved), dict(existing)
            else:
                offset = 0
    if guard is None:
        guard = new_guard()
    after = points[offset - 1].beat if offset else Fraction(-1)
    stride = max(64, (len(points) + 15) // 16)
    for index in range(offset, len(points)):
        point = points[index]
        if point.beat <= after:
            return None, conflicts
        if not guard.accepts(point):
            details = []
            signatures = set()
            for issue in getattr(guard, 'last_conflicts', ()):
                notes = tuple(sorted((str(note.beat), note.raw) for note in issue.notes))
                signatures.add((issue.conflict_type, round(issue.time, 7), notes))
                details.append(dict(kind=issue.conflict_type, time_sec=issue.time,
                    note_beats=[beat for beat, _ in notes],
                    notes=[dict(beat=beat, raw=raw) for beat, raw in notes]))
            if not signatures or _event_syntax_error(point.note_text):
                return None, conflicts
            second, finish, _, errors = guard._lifetime(point)
            if errors or second < 0 or finish > guard.audio_end + 1e-8:
                return None, conflicts
            if baseline is not None and not signatures <= baseline.keys():
                return None, conflicts
            for signature in signatures:
                conflicts[signature] = (point, details)
        guard.commit(point)
        after = point.beat
        if snapshots is not None and baseline is None and (index + 1) % stride == 0:
            snapshots[index + 1] = (deepcopy(guard), dict(conflicts))
    return guard, conflicts


def _motion(points, tempo, song, start, stop, cache, *, beam=24):
    stream = build_motion_stream(points, tempo, song.clock, motion_cache=cache)
    # Missing parse coverage cannot itself support an automatic layout edit.
    known = not any(start - .6 <= song.clock.at(Fraction(item['beat'])) <= stop + .35
                    for item in stream.coverage['unknown'])
    try:
        result = analyze(stream, start, stop, float(song.audio.duration_sec), beam, 1, False,
                         bottlenecks=True)
    except RuntimeError as error:
        if str(error) != 'No valid hand search state':
            raise
        return None
    steps = {second: cost for second, cost in result['bottlenecks'] if cost >= SEVERE_EDGE}
    return steps, result['coverage']['best_cost'], known


def _nearest_index(seconds, second):
    index = min(bisect_left(seconds, second), len(seconds) - 1)
    return index - 1 if index and second - seconds[index - 1] < seconds[index] - second else index


def rank_motion(prefix, trial, tempo, song, start, stop, cache):
    """Bounded soft penalty when even the best surviving route has a costly transition."""
    result = _motion([*prefix, *trial], tempo, song, song.clock.at(start), song.clock.at(stop), cache, beam=12)
    if result is None or not result[2]:
        return 0.
    return min(.18, .06 * sum(max(0., cost - SEVERE_EDGE) for cost in result[0].values()))


def _conflict_indices(points, conflicts):
    indices = {str(point.beat): index for index, point in enumerate(points)}
    groups = set()
    for (_, _, notes), (point, _) in conflicts.items():
        groups.add(tuple(sorted({indices[str(point.beat)], *(indices[b] for b, _ in notes if b in indices)})))
    return sorted(groups)


def _targets(points, seconds, conflicts, motion, prediction):
    conflicts = _conflict_indices(points, conflicts)
    plans = [(10.0 + len(group), group, 'native_conflict') for group in conflicts]
    plans.extend((10.0, (index,), 'native_conflict') for group in conflicts for index in group if len(group) > 1)
    if motion is not None and motion[2]:
        for second, severity in motion[0].items():
            index = _nearest_index(seconds, second)
            if abs(seconds[index] - second) <= .12:
                plans.append((severity, (index,), 'hand_path'))
                if index and seconds[index] - seconds[index - 1] <= .24:
                    plans.append((severity - .01, (index - 1, index), 'hand_path'))

    count = len(points)
    rewrite = prediction.get('rewrite', ())
    priorities = prediction.get('priority', ())
    partners = prediction.get('partners', ())
    index = 0
    while index < min(count, len(rewrite), len(priorities)):
        if rewrite[index] < .8:
            index += 1
            continue
        first = index
        while index + 1 < min(count, len(rewrite), len(priorities)) and rewrite[index + 1] >= .8:
            index += 1
        span = tuple(range(first, index + 1))
        peak = max(span, key=lambda i: priorities[i])
        priority = max(0., min(float(priorities[peak]), 1.))
        partner = int(partners[peak]) if peak < len(partners) else -1
        if 0 <= partner < count and partner not in span and abs(seconds[peak] - seconds[partner]) >= .5:
            plans.append((priority + .02, tuple(sorted((*span, partner))), 'learned_pair'))
        plans.append((priority, span, 'learned'))
        index += 1
    return sorted(plans, key=lambda plan: (-plan[0], plan[1], plan[2]))


def _tap_options(point):
    atoms = explicit_note_atoms(point.note_text)
    occupied = {atom[0] for atom in atoms}
    for index, atom in enumerate(atoms):
        match = PULSE.fullmatch(atom)
        if not match:
            continue
        pad, modifiers = match.groups()
        for offset in (1, -1, 2, -2, 3, -3, 4):
            other = str((int(pad) - 1 + offset) % 8 + 1)
            if other not in occupied:
                yield EventPoint(point.beat, '/'.join(sorted((*atoms[:index], other + modifiers, *atoms[index + 1:]))))


def _rhythm_and_gestures(points):
    # The solver may relocate a contact. A lower conflict count obtained by
    # deleting the held note or the answering tap is not a successful repair.
    return [(point.beat, Counter(tuple(part for part in atom_components(atom)
                                       if not part.startswith('P:'))
                                 for atom in explicit_note_atoms(point.note_text))) for point in points]


def _scopes(points, indices, end):
    groups = []
    for index in indices:
        if groups and index == groups[-1][-1] + 1:
            groups[-1].append(index)
        else:
            groups.append([index])
    for group in groups:
        first, last = group[0], group[-1]
        left = (points[first - 1].beat + points[first].beat) / 2 if first else Fraction(-1)
        right = (points[last].beat + points[last + 1].beat) / 2 if last + 1 < len(points) else end
        yield tuple(group), left, right


def _variants(points, indices, scopes, prediction, infill, model_attempts, reason):
    # The same bidirectional retained draft is used for each trial. Later
    # trials can choose different onsets and event counts inside the scopes.
    for attempt in range(model_attempts):
        variant = infill(points, scopes, prediction, free=bool(attempt))
        if variant is not None:
            yield variant, 'model_infill'
    if reason.startswith('learned'):
        return
    alternatives = [list(_tap_options(points[index])) for index in indices]
    for index, choices in zip(indices, alternatives):
        for option in choices:
            candidate = list(points)
            candidate[index] = option
            yield candidate, 'tap_relocation'
    if len(indices) > 1 and all(alternatives):
        # Bound the Cartesian product while giving a pair of changes one
        # transaction and requiring no speculative edits to either range.
        for turn in range(min(5, max(map(len, alternatives)))):
            candidate = list(points)
            for index, choices in zip(indices, alternatives):
                candidate[index] = choices[turn % len(choices)]
            yield candidate, 'joint_tap_relocation'


def _beats_round_trip(points, codec):
    for point in points:
        try:
            decoded, = codec.decode_points(codec.encode_points([point]))
            if decoded.beat != point.beat or explicit_note_atoms(decoded.note_text) != explicit_note_atoms(point.note_text):
                return False
        except ValueError:
            return False
    return True


def _remaining_bypasses(bypassed_events, conflicts):
    pending = {}
    for point, details in conflicts.values():
        pending[point.beat] = (point, details)
    old = {Fraction(row['beat']): row for row in bypassed_events}
    return [dict(old.get(beat, {}), beat=str(beat), note_text=point.note_text, conflicts=details,
                 reason=old.get(beat, {}).get('reason', 'levare_review_unresolved'))
            for beat, (point, details) in sorted(pending.items())]


def review(points, guard, *, codec, song, tempo, end_beat, new_guard, inspect, infill,
           bypassed_events, max_transactions=3, model_attempts=2):
    """Inspect the whole draft and atomically commit stronger complete drafts."""
    from collections import OrderedDict

    report = dict(policy='levare_draft_review_v1', status='completed', transactions=[])
    if len(points) < 2:
        report['status'] = 'skipped_short_chart'
        return points, guard, report

    end = float(song.audio.duration_sec)
    cache = OrderedDict()
    seconds = [song.clock.at(point.beat) for point in points]
    original = tuple((point.beat, point.note_text) for point in points)
    snapshots = {}
    current_guard, native = _native_replay(points, new_guard, snapshots=snapshots)
    if current_guard is None:
        report['status'] = 'draft_replay_failed'
        return points, guard, report
    motion = _motion(points, tempo, song, seconds[0], end, cache)
    prediction = inspect(points)
    report['draft_version'] = _version(points)
    report['initial_native_conflicts'] = len(native)
    report['initial_severe_frames'] = len(motion[0]) if motion is not None else None
    # The model can propose an arbitrarily long or disconnected musical span.
    # Bound actual default sampling work in units of events, including retries
    # at the transaction level. Oversized spans remain visible in the report.
    infill_budget = min(192, max(16, len(points) // 3))
    report['infill_event_budget'] = infill_budget
    tried = set()
    for _ in range(max_transactions):
        version = _version(points)
        pool = _targets(points, seconds, native, motion, prediction)
        proposal = next(((indices, reason) for _, indices, reason in pool
                         if (version, indices) not in tried), None)
        if proposal is None:
            break
        indices, reason = proposal
        tried.add((version, indices))
        scopes = list(_scopes(points, indices, end_beat))
        target_set = set(indices)
        retained = [point for index, point in enumerate(points) if index not in target_set]
        per_attempt = len(indices) + len(scopes)
        attempts = min(model_attempts, infill_budget // per_attempt)
        if reason.startswith('learned') and not prediction.get('human_preferences'):
            # An uncalibrated detector alone must not trigger expensive whole-
            # passage regeneration where the notes already align with the audio.
            if all(timing_evidence(points, song, left, right) >= .5 for _, left, right in scopes):
                attempts = 0
        infill_budget -= per_attempt * attempts
        masked = inspect(retained) if attempts and retained else None
        before_native = len(native)
        transaction = dict(base_version=version, event_ids=[str(points[i].beat) for i in indices],
                           ranges=[dict(after=str(left), before=str(right)) for _, left, right in scopes],
                           reason=reason, accepted=False, candidates=0, infill_attempts=attempts)
        report['transactions'].append(transaction)
        best = None
        seen = {tuple((point.beat, point.note_text) for point in points)}
        old = {point.beat: point.note_text for point in points}
        retained_keys = {(point.beat, point.note_text) for point in retained}
        start = max(seconds[0], min(seconds[i] for i in indices) - .65)
        stop = min(end, max(seconds[i] for i in indices) + .85)
        old_motion = _motion(points, tempo, song, start, stop, cache)
        old_acoustic = sum(timing_evidence(points, song, left, right) for _, left, right in scopes)
        score_to_keep = _rhythm_and_gestures([points[i] for i in indices])
        for candidate, source in _variants(points, indices, scopes, masked, infill, attempts, reason):
            key = tuple((point.beat, point.note_text) for point in candidate)
            if key in seen or len(candidate) < 2 or not retained_keys <= set(key):
                continue
            seen.add(key)
            changed = [point for point in candidate if (point.beat, point.note_text) not in retained_keys]
            if not reason.startswith('learned') and _rhythm_and_gestures(changed) != score_to_keep:
                continue
            if any(not any(left < point.beat < right for _, left, right in scopes) for point in changed):
                continue
            if not _beats_round_trip(changed, codec):
                continue
            transaction['candidates'] += 1
            acoustic = sum(timing_evidence(candidate, song, left, right) for _, left, right in scopes)
            if reason != 'native_conflict' and acoustic < old_acoustic - .08:
                continue
            trial_motion = _motion(candidate, tempo, song, start, stop, cache)
            if trial_motion is None and reason != 'native_conflict':
                continue
            old_steps, old_cost, old_known = old_motion or ({}, 0., False)
            steps, cost, known = trial_motion or ({}, 0., False)
            if reason != 'native_conflict' and old_known and known and any(not any(abs(second - previous) < .016 for previous in old_steps)
                                           for second in steps):
                continue
            route_win = old_known and known and (sum(old_steps.values()) - sum(steps.values()) >= .55)
            learned = None
            quality = 0.
            if reason != 'native_conflict' and not route_win:
                if not reason.startswith('learned') or not old_known or not known or cost > old_cost + .12:
                    continue
                learned = inspect(candidate)
                quality = float(learned.get('quality', 0.)) - float(prediction.get('quality', 0.))
                if quality < .15 or (not prediction.get('human_preferences') and acoustic <= old_acoustic):
                    continue
            # Full native replay is relatively expensive. Only replay candidates
            # that could still win; keep the original intact on budget exhaustion.
            replays = transaction.get('native_replays', 0)
            if replays >= 4:
                break
            transaction['native_replays'] = replays + 1
            trial_guard, trial_native = _native_replay(candidate, new_guard, native,
                snapshots=snapshots, original=original)
            if trial_guard is None or reason == 'native_conflict' and len(trial_native) >= before_native:
                continue
            score = (before_native - len(trial_native), sum(old_steps.values()) - sum(steps.values()),
                     quality, acoustic, old_cost - cost)
            if best is None or score > best[0]:
                best = score, candidate, trial_guard, trial_native, source, learned
            if reason == 'native_conflict' and not trial_native and not steps:
                break

        if best is None:
            continue
        _, candidate, trial_guard, trial_native, source, learned = best
        full_motion = _motion(candidate, tempo, song, song.clock.at(candidate[0].beat), end, cache)
        if reason != 'native_conflict' and (full_motion is None or (motion is not None and motion[2] and full_motion[2]
                                   and any(not any(abs(second - previous) < .016 for previous in motion[0])
                                           for second in full_motion[0]))):
            continue
        new = {point.beat: point.note_text for point in candidate}
        changes = [dict(event_id=str(beat), before=old.get(beat), after=new.get(beat))
                   for beat in sorted(old.keys() | new.keys()) if old.get(beat) != new.get(beat)]
        points, guard, native, motion = candidate, trial_guard, trial_native, full_motion
        seconds = [song.clock.at(point.beat) for point in points]
        prediction = inspect(points) if learned is None else learned
        bypassed_events[:] = _remaining_bypasses(bypassed_events, native)
        transaction.update(accepted=True, source=source, changes=changes, result_version=_version(points),
                           resolved_native_conflicts=before_native - len(native))

    report['final_version'] = _version(points)
    report['remaining_native_conflicts'] = len(native)
    report['remaining_severe_frames'] = len(motion[0]) if motion is not None else None
    report['accepted_transactions'] = sum(transaction['accepted'] for transaction in report['transactions'])
    return points, guard, report
