"""Seconds-addressed evidence and sparse chart-derived Levare supervision."""
from collections import Counter, OrderedDict, defaultdict
from bisect import bisect_left, bisect_right

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from maichart.composer_v2.data import _beats_at_seconds
from maichart.composer_v2.hand_timeline import describe
from maichart.legacy_hands import LINK_SECONDS
from maichart.composer_v2.motion_writing import contact, event_rows
from maichart.composer_v2.stream_data import StreamDataset, _SELECT_REFERENCE
from maichart.composer_v2.quality_data import stream_region_weight_fn
from .sections import PROFILE, acoustic_sections


EVIDENCE_VERSION = 'levare_audio_evidence_v2'
SUPERVISION_VERSION = 'levare_action_teacher_v2'
SELECTION_VERSION = 'levare_section_action_spans_v1'
MUSIC_DIM = 112
RELATION_DIM = 8
MAX_CHANGES = 32
MAX_CANDIDATES = 384
ESTABLISH, CHANGE, RELEASE = range(3)
MUSIC, MOVEMENT, INDEPENDENCE, OPEN = range(4)
# A small grounded vocabulary within the existing 64-entry learned codebook.
# Zero remains free; the other entries remain available for unlabelled ideas.
SWEEP, TURN, LIFT, REPRISE, HOLD, SLIDE, TOUCH, CHORD = range(1, 9)
ACTION_ROLES = ((MOVEMENT, ESTABLISH), (MOVEMENT, CHANGE), (INDEPENDENCE, RELEASE),
                (MUSIC, ESTABLISH), *((INDEPENDENCE, ESTABLISH),) * 4)


def _action(subject, operation, relation):
    if subject == MUSIC:
        return REPRISE
    if subject == MOVEMENT:
        return TURN if operation == CHANGE else SWEEP
    if operation == RELEASE:
        return LIFT
    for feature, action in ((1, SLIDE), (0, HOLD), (2, TOUCH)):
        if relation[feature]:
            return action
    return CHORD


def _select_changes(proposals, limit):
    # The planner has one operation per acoustic landmark and subject. Keep
    # rarer actions in collisions, then distribute slots across the song
    # within each action. A dense row of chords cannot erase a lone reprise.
    by_address = defaultdict(dict)
    for entry in proposals:
        options = by_address[entry[:2]]
        action = entry[-1]
        if action not in options or entry[5] > options[action][5]:
            options[action] = entry
    support = Counter(action for options in by_address.values() for action in options)
    groups = defaultdict(list)
    for address, options in sorted(by_address.items()):
        action = min(options, key=lambda a: (support[a], -options[a][5], a))
        groups[action].append(options[action])
    quotas = Counter()
    for _ in range(min(limit, len(by_address))):
        eligible = [a for a in groups if quotas[a] < len(groups[a])]
        action = min(eligible, key=lambda a: (quotas[a] / len(groups[a])**.5, len(groups[a]), a))
        quotas[action] += 1
    selected = []
    for action, count in quotas.items():
        group = groups[action]
        for chunk in np.array_split(np.arange(len(group)), count):
            mid = (chunk[0] + chunk[-1]) / 2
            i = max(chunk, key=lambda i: (group[i][5], -abs(i - mid)))
            selected.append(group[i])
    return sorted(selected, key=lambda entry: entry[:2])


def _nearest(sorted_values, queries):
    right = np.searchsorted(sorted_values, queries)
    right = np.minimum(right, len(sorted_values) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(np.abs(queries - sorted_values[left]) <= np.abs(queries - sorted_values[right]), left, right)


def _candidate_frames(stamps, mel):
    """Keep actual frame positions at acoustic changes and coverage through rests."""
    if len(stamps) < 3:
        return np.arange(len(stamps))
    bands = mel[:, :96].reshape(-1, 8, 12).mean(axis=2)
    energy = bands.mean(axis=1)
    flux = np.maximum(mel[:, 96], 0)
    timbre_change = np.abs(bands[1:] - bands[:-1]).mean(axis=1)
    # Include gradual arrivals, decays and changes confined to a quiet band.
    # Normalize unsupervised cues per recording, retaining their relative peaks.
    lag = min(12, len(bands) - 1)
    slow_delta = bands - bands[np.maximum(np.arange(len(bands)) - lag, 0)]
    scale = np.maximum(np.quantile(abs(slow_delta), .9, axis=0), 1.e-4)
    cues = np.stack((np.log1p(flux), np.r_[0., timbre_change],
                     np.maximum(slow_delta / scale, 0.).max(1),
                     np.maximum(-slow_delta / scale, 0.).max(1)), axis=1)
    cues /= np.maximum(np.quantile(cues, .9, axis=0), 1.e-4)
    strength = np.log1p(cues).max(1)
    smooth = np.convolve(energy, np.ones(9) / 9, mode='same') if len(energy) >= 9 else energy
    quiet = smooth <= np.quantile(smooth, .2)
    quiet_edges = np.r_[False, quiet[1:] != quiet[:-1]]
    strength += quiet_edges * max(float(np.quantile(strength, .8)), 1.e-5)
    bins = min(MAX_CANDIDATES // 3, max(1, int(np.ceil(stamps[-1] * 2))))
    # Coverage bins cap attention cost. They neither define sections nor snap
    # evidence timestamps to their centers.
    coverage = np.array_split(np.arange(len(stamps)), min(bins, len(stamps)))
    peaks = np.flatnonzero((strength[1:-1] >= strength[:-2]) & (strength[1:-1] > strength[2:])) + 1
    selected = {0, len(stamps) - 1}
    for group in coverage:
        selected.add(int(group[np.argmax(strength[group])]))
        integral = np.cumsum(np.maximum(energy[group] - np.min(energy[group]), 0.) + 1.e-6)
        selected.add(int(group[np.searchsorted(integral, integral[-1] / 2)]))
    extra = MAX_CANDIDATES - len(selected)
    ranked = sorted(peaks, key=lambda index: (-strength[index], index))
    selected.update([index for index in ranked if index not in selected][:extra])
    return np.array(sorted(selected), dtype=np.int64)


def _repeat_evidence(seconds, spectrogram):
    """Align local neighborhoods monotonically with one or two steps per frame."""
    distance = np.abs(seconds[:, None] - seconds[None, :])
    if len(seconds) < 2:
        return np.arange(len(seconds)), np.zeros(len(seconds), dtype=np.float32)
    # Neighborhood signature may repeat at a different tempo. Each side is
    # sampled independently in its own sequence of acoustic positions.
    bands = spectrogram[:, :96].reshape(-1, 8, 12).mean(axis=-1)
    vectors = bands - bands.mean(axis=-1, keepdims=True)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1.e-5)
    similarity = vectors @ vectors.T
    index = np.arange(len(seconds))

    def shift(matrix, before, after):
        return matrix[np.clip(index + before, 0, len(index) - 1)[:, None],
                      np.clip(index + after, 0, len(index) - 1)[None, :]]

    backward = np.maximum(shift(similarity, -1, -1), shift(similarity, -1, -2))
    forward = np.maximum(shift(similarity, 1, 1), shift(similarity, 1, 2))
    similarities = (2. * similarity + backward + forward) / 4.
    similarities[distance < 2.] = -1.
    match = similarities.argmax(axis=-1)
    score = np.clip(similarities[np.arange(len(seconds)), match], 0., 1.)
    return match, score.astype(np.float32)


def audio_evidence(song, cache_dir=None):
    """Use only frozen acoustic banks and clock; no authored chart access."""
    audio = song.audio
    timestamps = np.asarray(audio.mel_times_sec, dtype=np.float64)
    mel = np.asarray(audio.mel, dtype=np.float32)
    if not len(timestamps):
        timestamps = np.zeros(1, dtype=np.float64)
        mel = np.zeros((1, 98), dtype=np.float32)
    from .cache import read_or_build
    def landmarks():
        selection = _candidate_frames(timestamps, mel)
        matches, scores = _repeat_evidence(timestamps[selection], mel[selection])
        return dict(indices=selection, matches=matches, scores=scores)
    def valid(data):
        idx = data['indices']
        match = data['matches']
        return (idx.ndim == 1 and 0 < len(idx) <= MAX_CANDIDATES and match.shape == idx.shape
                and data['scores'].shape == idx.shape and idx.dtype.kind in 'iu' and match.dtype.kind in 'iu'
                and idx[0] >= 0 and idx[-1] < len(mel) and np.all(np.diff(idx) > 0)
                and match.min() >= 0 and match.max() < len(idx) and np.isfinite(data['scores']).all())
    identity = audio.identity if audio.identity.get('audio_sha256') else None
    data = read_or_build(cache_dir, EVIDENCE_VERSION, identity, landmarks, valid)
    selection, matches, similarity = (data[key] for key in ('indices', 'matches', 'scores'))
    seconds = timestamps[selection]
    frame_mel = mel[selection]
    _, semantic, semantic_valid = audio.sample(seconds)
    intervals = np.diff(seconds, prepend=0.)
    onward = np.diff(seconds, append=float(audio.duration_sec))
    bands = frame_mel[:, :96].reshape(-1, 8, 12).mean(axis=2)
    differences = (bands - bands[matches]) * similarity[:, None]
    auxiliary = np.column_stack((
        np.log1p(intervals), np.log1p(np.maximum(onward, 0.)),
        seconds / max(float(audio.duration_sec), 1.e-6), bands.mean(axis=1),
        similarity, (seconds[matches] - seconds) / max(float(audio.duration_sec), 1.e-6),
        differences,
    ))
    return {
        'levare_music_section': torch.from_numpy(acoustic_sections(frame_mel)),
        'levare_music': torch.from_numpy(np.column_stack((frame_mel, auxiliary)).astype(np.float32)),
        'levare_music_semantic': torch.from_numpy(np.asarray(semantic, dtype=np.float32)),
        'levare_music_semantic_mask': torch.from_numpy(np.asarray(semantic_valid, dtype=bool)),
        'levare_music_seconds': torch.from_numpy(seconds.astype(np.float32)),
        'levare_music_beats': torch.from_numpy(_beats_at_seconds(song.clock, seconds).astype(np.float32)),
        'levare_music_mask': torch.ones(len(seconds), dtype=torch.bool),
        'levare_music_repeat': torch.from_numpy(matches.astype(np.int64)),
        'levare_music_repeat_score': torch.from_numpy(similarity),
    }


def _quality_curve(song, seconds):
    quality = song.quality or {}
    unmarked = float(quality.get('unmarked_weight', 1.))
    values = np.full(len(seconds), unmarked, dtype=np.float32)
    weight_fn = stream_region_weight_fn(unmarked)
    for region in quality.get('regions', ()):
        inside = (seconds >= float(region['start_sec'])) & (seconds < float(region['end_sec']))
        values[inside] = min(weight_fn(region))
    return values * float(quality.get('weight', 1.))


def _writer_pair(item, song, codec, begin, end, rotation):
    """A witnessed decision for a same-prefix comparison of two intentions."""
    if song.learning_role == 'mechanics' or begin >= end:
        return None
    first = max(0, begin - 2)
    points = song.points[first:end]
    beats = [float(p.beat) for p in points]
    times = song.clock.at_floats(beats)
    approved = _quality_curve(song, times) > 0
    keys = [contact(p.note_text)[1] for p in points]
    motions = {}
    for i in range(max(2, begin - first), len(points)):
        a, b, c = keys[i-2:i+1]
        if not (a and b and c and approved[i-2:i+1].all() and max(np.diff(times[i-2:i+1])) <= LINK_SECONDS):
            continue
        step = (b - a) % 8
        if step not in (1, 7):
            continue
        forward = (b - 1 + step) % 8 + 1
        if c in (forward, a) and all(f'P:{pad}' in codec.ids for pad in (a, c, forward)):
            motions[np.float32(beats[i])] = (codec.ids[f'P:{c}'], codec.ids[f'P:{forward}'], codec.ids[f'P:{a}'])
    labels = item['labels'].numpy()
    valid = item['token_weights'].numpy() > 0
    clocks = item['token_beats'].numpy()
    input_ids = item['input_ids'].numpy()
    motion, kinds = [], []
    hold, slide = codec.ids.get('N:hold'), codec.ids.get('N:slide')
    for pos in np.flatnonzero(valid & (input_ids == codec.ids.get('N:tap', -1))):
        pair = motions.get(clocks[pos])
        if pair and labels[pos] == pair[0]:
            motion.append((int(pos), SWEEP, TURN, pair[1], pair[2]))
    if hold is not None and slide is not None:
        kinds = [(int(pos), HOLD, SLIDE, hold, slide) for pos in np.flatnonzero(valid & np.isin(labels, (hold, slide)))]
    choices = (motion if rotation % 2 else kinds) or motion or kinds
    return choices[(rotation // 2) % len(choices)] if choices else None


def teacher_plan(song, evidence, *, landmark_actions=False):
    """Sparse physical/contact transitions as weak, explicitly weighted demonstrations."""
    fields = {
        'levare_plan_positions': torch.empty(0, dtype=torch.long),
        'levare_plan_objects': torch.empty(0, dtype=torch.long),
        'levare_plan_ops': torch.empty(0, dtype=torch.long),
        'levare_plan_actions': torch.empty(0, dtype=torch.long),
        'levare_plan_relation': torch.empty((0, RELATION_DIM), dtype=torch.float32),
        'levare_plan_seconds': torch.empty(0),
        'levare_plan_weights': torch.empty(0),
        'levare_plan_mask': torch.empty(0, dtype=torch.bool),
    }
    if landmark_actions:
        stamps = evidence['levare_music_seconds'].numpy()
        fields['levare_action_evidence'] = torch.zeros((len(stamps), len(ACTION_ROLES)))
        fields['levare_action_observed'] = torch.zeros(len(stamps), dtype=torch.bool)
        fields['levare_sustain_logtime'] = torch.full((len(stamps), 2), -1.)
        fields['levare_section_target'] = torch.zeros((len(stamps), len(PROFILE)))
        fields['levare_section_observed'] = torch.zeros(len(stamps), dtype=torch.bool)
    if getattr(song, 'learning_role', 'full') == 'mechanics' or not song.points:
        return fields
    seconds = song.clock.at_floats([float(point.beat) for point in song.points])
    approved = _quality_curve(song, seconds)
    observed, valid = event_rows(song.points, approved > 0)
    candidates = evidence['levare_music_seconds'].numpy()
    repeat_matches = evidence['levare_music_repeat'].numpy()
    repeat_scores = evidence['levare_music_repeat_score'].numpy()
    nearest_candidates = _nearest(candidates, seconds)
    if landmark_actions:
        observable = ((candidates >= seconds[0]) & (candidates <= seconds[-1])
                      & (_quality_curve(song, candidates) > 0))
        fields['levare_action_observed'] = torch.from_numpy(observable)
    proposals = []

    def propose(second, subject, operation, relation, reliability):
        if not (0 <= second <= song.audio.duration_sec) or reliability <= 0.:
            return
        idx = int(_nearest(candidates, np.asarray(second)))
        proposals.append((idx, subject, operation, relation, float(second), float(reliability),
                          _action(subject, operation, relation)))

    spans = []
    keys = np.asarray([contact(p.note_text)[1] for p in song.points])
    steps = np.diff(keys, prepend=0) % 8
    neighbours = ((keys > 0) & (np.roll(keys, 1) > 0) & np.isin(steps, (1, 7))
                  & (np.diff(seconds, prepend=seconds[0]) <= LINK_SECONDS) & (approved > 0)
                  & np.roll(approved > 0, 1))
    neighbours[0] = False
    sweeping = neighbours & np.roll(neighbours, 1) & (steps == np.roll(steps, 1))
    if landmark_actions:
        ids = evidence['levare_music_section'].numpy()
        starts = candidates[np.r_[True, np.diff(ids) != 0]]
        # Integrate approved recording time, including internal rests. Avoid
        # inventing rests before the first event or after the last event.
        cuts = [*starts, seconds[0], seconds[-1], float(song.audio.duration_sec)]
        for region in (song.quality or {}).get('regions', ()):
            cuts.extend((region['start_sec'], region['end_sec']))
        cuts = np.unique(np.clip(cuts, seconds[0], seconds[-1]))
        mid = .5 * (cuts[1:] + cuts[:-1])
        def sections_at(times):
            return np.maximum(0, np.searchsorted(starts, times, side='right') - 1)
        exposure = np.bincount(sections_at(mid), weights=np.diff(cuts) * (_quality_curve(song, mid) > 0),
                               minlength=len(starts))
        counts = np.zeros((len(starts), len(PROFILE)))
        linked = np.diff(seconds, prepend=seconds[0]) <= LINK_SECONDS
        turn = observed[:, 10].astype(bool) & valid[:, 10].astype(bool) & linked & np.roll(linked, 1)
        sweep_start = np.zeros(len(seconds), dtype=bool)
        sweep_start[:-2] = (sweeping & ~np.roll(sweeping, 1))[2:]
        events = np.column_stack((np.ones(len(seconds)), np.maximum(observed[:, 1], observed[:, 2]),
                                  observed[:, 5], sweep_start, turn))
        np.add.at(counts, sections_at(seconds), events * (approved > 0)[:, None])
        profile = np.log1p(counts / np.maximum(exposure[:, None], 1e-6))
        fields['levare_section_target'] = torch.from_numpy(profile[ids].astype(np.float32))
        fields['levare_section_observed'] = torch.from_numpy(exposure[ids] > 0)
    for index, (point, second) in enumerate(zip(song.points, seconds)):
        _, durations = describe(point.note_text, song.clock.bpm(point.beat))
        for pad, _, duration in durations:
            spans.append((index, duration, pad == 0))
        if approved[index] <= 0.:
            continue
        row = observed[index]
        relation = np.asarray((row[1], row[2], max(row[3], row[4]), row[5], row[6],
                               row[7], row[9], row[10]), dtype=np.float32)
        if np.any(relation[:4]):
            propose(second, INDEPENDENCE, ESTABLISH, relation, approved[index] * .7)
        linked = index >= 2 and np.max(np.diff(seconds[index - 2:index + 1])) <= LINK_SECONDS
        if sweeping[index] and not sweeping[index - 1]:
            propose(seconds[index - 2], MOVEMENT, ESTABLISH, relation, min(approved[index - 2:index + 1]) * .5)
        if linked and row[10] and valid[index, 10]:
            propose(second, MOVEMENT, CHANGE, relation, min(approved[index - 2:index + 1]) * .5)
        candidate = nearest_candidates[index]
        if linked and repeat_scores[candidate] > .93 and np.any(relation[5:]):
            match_seconds = candidates[repeat_matches[candidate]]
            match = int(_nearest(seconds, np.asarray(match_seconds)))
            if match >= 2 and match < index and abs(seconds[match] - match_seconds) <= .12:
                other_rows = observed[match, [7, 9, 10]]
                if np.array_equal(other_rows, relation[5:]):
                    propose(second, MUSIC, ESTABLISH, relation,
                            min(approved[index - 2:index + 1].min(),
                                approved[match - 2:match + 1].min()) * .35)
    if spans:
        sources, durations, slides = map(np.asarray, zip(*spans))
        starts = seconds[sources]
        ends = starts + durations
        reliability = np.minimum(approved[sources], _quality_curve(song, ends))
        if landmark_actions:
            keep = reliability > 0
            addresses = (nearest_candidates[sources[keep]], slides[keep].astype(np.intp))
            np.maximum.at(fields['levare_sustain_logtime'].numpy(), addresses, np.log1p(durations[keep]))
        # A release ends the occupation only if no overlapping hold or
        # slide extends beyond it. Starts are already in chart order.
        preceding = np.searchsorted(starts, ends, side='right') - 1
        releases = np.maximum.accumulate(ends)[preceding] <= ends + 1.e-8
        empty_relation = np.zeros(RELATION_DIM, dtype=np.float32)
        for end, weight in zip(ends[releases], reliability[releases]):
            propose(end, INDEPENDENCE, RELEASE, empty_relation, weight * .65)

    if not proposals:
        return fields
    if landmark_actions:
        # Different actions at a single acoustic address are simultaneously
        # valid. Keep the full observations before any teaching-example cap.
        dense = fields['levare_action_evidence'].numpy()
        for position, _, _, _, _, weight, action in proposals:
            dense[position, action - 1] = max(dense[position, action - 1], weight)
    ordered = _select_changes(proposals, MAX_CHANGES)
    positions, objects, ops, relations, stamps, weights, actions = zip(*ordered)
    return {**fields,
        'levare_plan_positions': torch.tensor(positions),
        'levare_plan_objects': torch.tensor(objects),
        'levare_plan_ops': torch.tensor(ops),
        'levare_plan_actions': torch.tensor(actions),
        'levare_plan_relation': torch.from_numpy(np.stack(relations)),
        'levare_plan_seconds': torch.tensor(stamps, dtype=torch.float32),
        'levare_plan_weights': torch.tensor(weights, dtype=torch.float32),
        'levare_plan_mask': torch.ones(len(ordered), dtype=torch.bool),
    }


class LevareDataset(StreamDataset):
    """Keep Composer v2 literal events and cache formats with Levare evidence."""
    levare_stream = True

    def trial_bounds(self, song, after, end):
        """Bound competing drafts by upcoming musical evidence on this recording."""
        from fractions import Fraction
        evidence = self.stream_music(song)
        grid = evidence['levare_music_beats'].numpy()
        first = int(np.searchsorted(grid, float(after), side='right'))
        if first >= len(grid):
            return end, end
        # Restrict the number of acoustic landmarks examined, independent of tempo.
        last = min(len(grid), first + 9)
        local = evidence['levare_music'][first:last].numpy()
        variation = np.abs(np.diff(local[:, :96], axis=0, prepend=local[:1, :96])).mean(1)
        energy = np.maximum(local[:, 96], 0.)
        prominence = variation / (variation.max() + 1.e-6) + energy / (energy.max() + 1.e-6)
        pivot = min(len(local) - 1, 1 + int(np.argmax(prominence[1:]))) if len(local) > 1 else 0
        stop = min(end, Fraction(str(float(grid[first + pivot]))))
        commit = min(stop, Fraction(str(float(grid[first]))))
        return stop, commit

    def __init__(self, *args, preference_file=None, landmark_actions=False, free_phrase_targets=False, **kwargs):
        self.landmark_actions = landmark_actions
        self.free_phrase_targets = free_phrase_targets
        for policy in ('intent_policy', 'timing_recovery_policy', 'musical_context_policy'):
            kwargs[policy] = 'off'
        kwargs['reference_augmentation'] = False
        super().__init__(*args, **kwargs)
        self._plan_owners = {}
        for row, (song_index, begin) in enumerate(self.windows):
            if song_index not in self._plan_owners:
                self._plan_owners[song_index] = row
        self._teacher_cache = OrderedDict()
        self._free_phrase_cache = OrderedDict()
        self._preferences = {}
        self._preference_writer_sources = {}
        self._preference_writer_cache = OrderedDict()
        self.preference_identity = None
        if preference_file is not None:
            from .preferences import load_preferences
            self._preferences, self._preference_writer_sources, self.preference_identity, skipped = load_preferences(
                preference_file, self.songs, self._plan_owners, self.codec)
            self.audit['levare_preferences'] = {**self.preference_identity, 'skipped': skipped}
        if self._structured():
            self.audit['rhythm_structure'] = dict(policy=self.structure_policy,
                                                  reference='committed_acoustic_match',
                                                  envelope='v2_onset_envelope_native_audio_positions',
                                                  augmentation=False)
        self.audit['levare'] = dict(evidence_version=EVIDENCE_VERSION,
                                    supervision_version=SUPERVISION_VERSION,
                                    targets='whole_events_by_token_budget',
                                    audio_time='recording_seconds')

    def history_boundary(self, points, prefix_end, offsets=None):
        end = len(points) if prefix_end is None else prefix_end
        if offsets is not None and end:
            # The vocabulary check already encoded every immutable source event.
            # Keep exactly the same suffix as the backwards scan, including a
            # last event that alone exceeds the nominal history budget.
            required = offsets[end] - (self.max_tokens // 2 - 5)
            if required <= 0:
                return 0
            index = int(offsets[:end].searchsorted(required))
            return points[min(index, end - 1)].beat
        tokens = 5
        for index in range(end - 1, -1, -1):
            tokens += len(self.codec.encode_points((points[index],)))
            if tokens > self.max_tokens // 2:
                return points[index + 1].beat if index + 1 < end else points[index].beat
        return 0

    def _reference_argument(self, index):
        # Evaluation calls this explicitly before asking build_stream to infer.
        return _SELECT_REFERENCE

    def stream_music(self, song):
        if not hasattr(self, '_evidence_cache'):
            self._evidence_cache = OrderedDict()
        key = song.stream_cache_key or (str(song.audio_path), id(song.audio))
        if key not in self._evidence_cache:
            self._evidence_cache[key] = audio_evidence(song, getattr(self, 'cache_dir', None))
        self._evidence_cache.move_to_end(key)
        if len(self._evidence_cache) > 16:
            self._evidence_cache.popitem(last=False)
        return self._evidence_cache[key]

    def repeat_reference(self, song, points, cursor, boundary, prefix_end):
        """Retrieve previously written events around an acoustic correspondence."""
        evidence = self.stream_music(song)
        seconds = evidence['levare_music_seconds'].numpy()
        query = int(_nearest(seconds, np.asarray(song.clock.at(cursor))))
        anchor = int(evidence['levare_music_repeat'][query])
        if anchor >= query or float(evidence['levare_music_repeat_score'][query]) < .82:
            return ()
        beats = evidence['levare_music_beats'].numpy()
        # Extend only while neighboring acoustic correspondences align. The
        # complete event count is constrained separately by the token budget.
        first = last = anchor
        for direction in (-1, 1):
            index, previous = query + direction, anchor
            while 0 <= index < len(beats):
                other = int(evidence['levare_music_repeat'][index])
                if (not 1 <= direction * (other - previous) <= 2 or other >= query
                        or float(evidence['levare_music_repeat_score'][index]) < .82):
                    break
                if direction < 0:
                    first = other
                else:
                    last = other
                index += direction
                previous = other
        left_edge = (beats[first - 1] + beats[first]) / 2. if first else beats[0]
        right_edge = (beats[last] + beats[last + 1]) / 2. if last + 1 < len(beats) else beats[last]
        right_edge = min(float(boundary), float(right_edge))
        if right_edge <= left_edge:
            return ()
        if prefix_end is None:
            authored = [point.beat for point in points]
            prefix_end = len(points)
        else:
            authored = song.point_beats
        left = bisect_left(authored, float(left_edge), hi=prefix_end)
        right = bisect_left(authored, right_edge, lo=left, hi=prefix_end)
        reference = points[left:right]
        if not reference or not self._reference_points_approved(song, reference):
            return ()
        budget = self.max_tokens // 16
        near = bisect_left(authored, float(beats[anchor]), lo=left, hi=right)
        selected = []
        nearest_first = sorted(range(left, right), key=lambda index: (abs(index - near), index))
        offsets = getattr(song, 'history_token_offsets', None) if points is getattr(song, 'points', None) else None
        for index in nearest_first:
            length = (offsets[index + 1] - offsets[index] if offsets is not None
                      else len(self.codec.encode_points((points[index],))))
            if length > budget:
                break
            selected.append(index)
            budget -= length
        return [points[index] for index in sorted(selected)]

    @staticmethod
    def local_frames(song, anchors):
        centers = np.rint(song.clock.at_floats(anchors) * 100).astype(np.int64)
        tiles = centers[:, None] + np.arange(-48, 65, dtype=np.int64)[None, :]
        unique = np.unique(tiles)
        return _beats_at_seconds(song.clock, tiles / 100.), np.searchsorted(unique, tiles), unique / 100.

    def tile(self, song, anchor, *, include_beat_features=True):
        beats, _, seconds = self.local_frames(song, [anchor])
        mel, semantic, valid = song.audio.sample(seconds)
        tile = dict(local_audio=torch.from_numpy(mel),
                    local_semantic=torch.from_numpy(semantic),
                    local_semantic_mask=torch.from_numpy(valid),
                    local_mask=torch.from_numpy((seconds >= 0.) & (seconds <= song.audio.duration_sec)),
                    local_beats=torch.from_numpy(beats[0].astype(np.float32)))
        if self._structured():
            from maichart.composer_v2.rhythm_structure import onset_envelope
            tile['local_envelope'] = torch.as_tensor(onset_envelope(song.audio, song.clock, beats[0]))
        if include_beat_features:
            tile.update({key: value[0] for key, value in self.beat_features(song, [anchor]).items()})
        return tile

    def add_stream_evidence(self, output, song, clocks):
        evidence = self.stream_music(song)
        output.update(evidence)
        times = song.clock.at_floats(clocks)
        output['levare_token_seconds'] = torch.from_numpy(times.astype(np.float32))

    def phrase_targets(self, song_index, evidence=None):
        from .cache import read_or_build
        from .phrase_codes import FEATURES, TARGET_VERSION, boundaries

        if song_index not in self._free_phrase_cache:
            song = self.songs[song_index]
            evidence = self.stream_music(song) if evidence is None else evidence
            identity = (EVIDENCE_VERSION, song.chart_sha256, song.difficulty, song.audio.identity,
                        song.quality, song.learning_role) if song.chart_sha256 else None

            def valid(data):
                spans, anchors = data['spans'], data['anchors']
                return (anchors.ndim == 1 and spans.shape == (len(anchors), 2)
                        and data['features'].shape == (len(anchors), FEATURES)
                        and data['ends'].shape == anchors.shape
                        and np.isfinite(data['features']).all() and np.isfinite(data['ends']).all()
                        and np.issubdtype(spans.dtype, np.integer)
                        and np.issubdtype(anchors.dtype, np.integer)
                        and ((spans >= 0) & (spans <= len(song.points))).all()
                        and ((anchors >= 0) & (anchors < len(evidence['levare_music_seconds']))).all())

            self._free_phrase_cache[song_index] = read_or_build(
                self.cache_dir, TARGET_VERSION, identity,
                lambda: boundaries(song, evidence, lambda seconds: _quality_curve(song, seconds)), valid)
        self._free_phrase_cache.move_to_end(song_index)
        if len(self._free_phrase_cache) > 32:
            self._free_phrase_cache.popitem(last=False)
        return self._free_phrase_cache[song_index]

    def phrase_codebook_examples(self):
        from .phrase_codes import FEATURES
        # Uniform chart coverage avoids spending the whole initialization
        # budget on a few unusually long or dense charts.
        indices = np.linspace(0, len(self.songs) - 1, min(256, len(self.songs)), dtype=int)
        samples = []
        for index in indices:
            features = self.phrase_targets(int(index))['features']
            if len(features):
                sample = np.linspace(0, len(features) - 1, min(32, len(features)), dtype=int)
                samples.append(features[sample])
        return np.concatenate(samples, axis=0) if samples else np.empty((0, FEATURES), np.float32)

    def add_phrase_target(self, output, song_index, begin, end):
        from .phrase_codes import FEATURES

        values = self.phrase_targets(song_index, output)
        output['levare_free_phrase_features'] = torch.zeros(1, FEATURES)
        output['levare_free_phrase_span'] = torch.zeros(1, 3)
        output['levare_free_phrase_positions'] = torch.zeros(1, 2, dtype=torch.long)
        spans = values['spans']
        if not len(spans):
            return
        overlap = np.minimum(end, spans[:, 1]) - np.maximum(begin, spans[:, 0])
        row = int(overlap.argmax())
        if overlap[row] < 4:
            return
        song = self.songs[song_index]
        anchor = int(values['anchors'][row])
        seconds = output['levare_music_seconds'].numpy()
        section = output['levare_music_section'].numpy()
        others = np.flatnonzero((section == section[anchor]) & (abs(seconds - seconds[anchor]) >= .6)
                                & ~np.isin(np.arange(len(seconds)), values['anchors']))
        negative = int(others[np.argmin(abs(seconds[others] - seconds[anchor]))]) if len(others) else anchor
        tail = float(values['ends'][row])
        tail_beat = _beats_at_seconds(song.clock, np.asarray([tail]))[0]
        output['levare_free_phrase_features'][0] = torch.from_numpy(values['features'][row])
        output['levare_free_phrase_span'][0] = torch.tensor(
            [float(output['levare_music_beats'][anchor]), tail_beat, tail - seconds[anchor]])
        output['levare_free_phrase_positions'][0] = torch.tensor([anchor, negative])

    def __getitem__(self, index):
        output = super().__getitem__(index)
        output['levare_edit_example'] = (index + self.training_epoch) % 8 == 0
        output['levare_draft_token_ids'] = self.codec.tgt_id, self.codec.at_id
        song_index, begin = self.windows[index]
        if self.free_phrase_targets:
            self.add_phrase_target(output, song_index, begin, self.ranges[index])
            output['levare_phrase_foil'] = (index + self.training_epoch) % 2 == 0
            return output
        if song_index not in self._teacher_cache:
            from .cache import read_or_build
            song = self.songs[song_index]
            identity = (EVIDENCE_VERSION, song.chart_sha256, song.difficulty, song.audio.identity,
                        song.quality, song.learning_role) if song.chart_sha256 else None
            def build():
                return {k: v.numpy() for k, v in teacher_plan(song, output, landmark_actions=self.landmark_actions).items()}
            def valid(data):
                idx = data['levare_plan_positions']
                if self.landmark_actions:
                    n = len(output['levare_music'])
                    dense = data['levare_action_evidence']
                    if (dense.shape != (n, len(ACTION_ROLES)) or not np.isfinite(dense).all() or (dense < 0).any()
                            or data['levare_action_observed'].shape != (n,) or data['levare_action_observed'].dtype != np.bool_
                            or data['levare_section_target'].shape != (n, len(PROFILE)) or
                            not np.isfinite(data['levare_section_target']).all() or data['levare_section_observed'].shape != (n,)
                            or data['levare_sustain_logtime'].shape != (n, 2) or not np.isfinite(data['levare_sustain_logtime']).all()):
                        return False
                return (idx.ndim == 1 and len(idx) <= MAX_CHANGES and idx.dtype.kind in 'iu' and
                        (not len(idx) or (idx.min() >= 0 and idx.max() < len(output['levare_music'])))
                        and data['levare_plan_relation'].shape == (len(idx), RELATION_DIM)
                        and all(data['levare_plan_' + k].shape == idx.shape for k in
                                ('objects', 'ops', 'actions', 'seconds', 'weights', 'mask'))
                        and np.all((data['levare_plan_actions'] >= SWEEP) & (data['levare_plan_actions'] <= CHORD)))
            version = SELECTION_VERSION if self.landmark_actions else SUPERVISION_VERSION
            values = read_or_build(self.cache_dir, version, identity, build, valid)
            self._teacher_cache[song_index] = {k: torch.from_numpy(v) for k, v in values.items()}
        self._teacher_cache.move_to_end(song_index)
        if len(self._teacher_cache) > 32:
            self._teacher_cache.popitem(last=False)
        output.update(self._teacher_cache[song_index])
        output['levare_plan_owner'] = self._plan_owners[song_index] == index
        rotation = index + self.training_epoch
        output['levare_pair_exercise'] = rotation % 4 == 1
        output['levare_writer_pair'] = _writer_pair(output, self.songs[song_index], self.codec,
                                                   self.windows[index][1], self.ranges[index], rotation)
        if output['levare_plan_owner'] and song_index in self._preferences:
            from .preferences import writer_batches
            sources = self._preference_writer_sources.get(song_index, {})
            if song_index not in self._preference_writer_cache:
                self._preference_writer_cache[song_index] = writer_batches(self, self.songs[song_index], sources)
                if len(self._preference_writer_cache) > 8:
                    self._preference_writer_cache.popitem(last=False)
            self._preference_writer_cache.move_to_end(song_index)
            batches = self._preference_writer_cache[song_index]
            preference = self._preferences[song_index]
            output['levare_preference'] = {**preference, **{
                side: {**preference[side], 'writer_batch': batches.get(side)} for side in ('a', 'b')
            }}
        return output


def collate_evidence(items, output):
    if 'levare_phrase_foil' in items[0]:
        output['levare_phrase_foil'] = items[0]['levare_phrase_foil']
    if 'levare_draft_token_ids' in items[0]:
        # Count on the final CPU batch, after any prefix replacement, to avoid
        # making the GPU finish the whole writer before starting the review.
        target_id, onset_id = items[0]['levare_draft_token_ids']
        ids = output['input_ids'].numpy()
        after_target = np.logical_or.accumulate(ids == target_id, axis=1)
        output['levare_draft_events'] = int(np.count_nonzero(after_target & (ids == onset_id), axis=1).max())
    if items[0].get('levare_pair_exercise'):
        output['levare_writer_pairs'] = [(i, *it['levare_writer_pair']) for i, it in enumerate(items)
                                         if it.get('levare_writer_pair') is not None]
    if 'levare_edit_example' in items[0]:
        output['levare_edit_example'] = [it['levare_edit_example'] for it in items]
    for key in items[0]:
        if key.startswith('levare_') and torch.is_tensor(items[0][key]):
            output[key] = pad_sequence([item[key] for item in items], batch_first=True)
    if 'levare_plan_owner' in items[0]:
        output['levare_plan_owner'] = torch.tensor([item['levare_plan_owner'] for item in items], dtype=torch.bool)
    preferences = [dict(row=index, **item['levare_preference']) for index, item in enumerate(items)
                   if 'levare_preference' in item]
    if preferences:
        output['levare_preferences'] = preferences
