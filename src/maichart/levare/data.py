"""Seconds-addressed evidence and sparse chart-derived Levare supervision."""
from collections import OrderedDict
from bisect import bisect_left, bisect_right

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from maichart.composer_v2.data import _beats_at_seconds
from maichart.composer_v2.hand_timeline import describe
from maichart.legacy_hands import LINK_SECONDS
from maichart.composer_v2.motion_writing import event_rows
from maichart.composer_v2.stream_data import StreamDataset, _SELECT_REFERENCE
from maichart.composer_v2.quality_data import stream_region_weight_fn


EVIDENCE_VERSION = 'levare_audio_evidence_v2'
SUPERVISION_VERSION = 'levare_sparse_event_teacher_v1'
MUSIC_DIM = 112
RELATION_DIM = 8
MAX_CHANGES = 32
MAX_CANDIDATES = 384
ESTABLISH, CHANGE, RELEASE = range(3)
MUSIC, MOVEMENT, INDEPENDENCE, OPEN = range(4)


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


def teacher_plan(song, evidence):
    """Sparse physical/contact transitions as weak, explicitly weighted demonstrations."""
    fields = {
        'levare_plan_positions': torch.empty(0, dtype=torch.long),
        'levare_plan_objects': torch.empty(0, dtype=torch.long),
        'levare_plan_ops': torch.empty(0, dtype=torch.long),
        'levare_plan_relation': torch.empty((0, RELATION_DIM), dtype=torch.float32),
        'levare_plan_seconds': torch.empty(0),
        'levare_plan_weights': torch.empty(0),
        'levare_plan_mask': torch.empty(0, dtype=torch.bool),
    }
    if getattr(song, 'learning_role', 'full') == 'mechanics' or not song.points:
        return fields
    seconds = song.clock.at_floats([float(point.beat) for point in song.points])
    approved = _quality_curve(song, seconds)
    observed, valid = event_rows(song.points, approved > 0)
    candidates = evidence['levare_music_seconds'].numpy()
    repeat_matches = evidence['levare_music_repeat'].numpy()
    repeat_scores = evidence['levare_music_repeat_score'].numpy()
    nearest_candidates = _nearest(candidates, seconds)
    proposals = []

    def propose(second, source, subject, operation, relation, reliability):
        if not (0 <= second <= song.audio.duration_sec) or reliability <= 0.:
            return
        idx = int(_nearest(candidates, np.asarray(second)))
        proposals.append((idx, subject, operation, relation, float(second), float(reliability), source))

    spans = []
    for index, (point, second) in enumerate(zip(song.points, seconds)):
        _, durations = describe(point.note_text, song.clock.bpm(point.beat))
        for _, trace, end in durations:
            spans.append((second, second + trace, second + end, index))
        if approved[index] <= 0.:
            continue
        row = observed[index]
        relation = np.asarray((row[1], row[2], max(row[3], row[4]), row[5], row[6],
                               row[7], row[9], row[10]), dtype=np.float32)
        if np.any(relation[:4]):
            propose(second, index, INDEPENDENCE, ESTABLISH, relation, approved[index] * .7)
        linked = index >= 2 and np.max(np.diff(seconds[index - 2:index + 1])) <= LINK_SECONDS
        if linked and valid[index, 9] and row[9] and not (valid[index - 1, 9] and observed[index - 1, 9]):
            propose(seconds[index - 2], index - 2, MOVEMENT, ESTABLISH, relation,
                    min(approved[index - 2:index + 1]) * .5)
        if linked and row[10] and valid[index, 10]:
            propose(second, index, MOVEMENT, CHANGE, relation, min(approved[index - 2:index + 1]) * .5)
        candidate = nearest_candidates[index]
        if linked and repeat_scores[candidate] > .93 and np.any(relation[5:]):
            match_seconds = candidates[repeat_matches[candidate]]
            match = int(_nearest(seconds, np.asarray(match_seconds)))
            if match >= 2 and match < index and abs(seconds[match] - match_seconds) <= .12:
                other_rows = observed[match, [7, 9, 10]]
                if np.array_equal(other_rows, relation[5:]):
                    propose(second, index, MUSIC, ESTABLISH, relation,
                            min(approved[index - 2:index + 1].min(),
                                approved[match - 2:match + 1].min()) * .35)
    if spans:
        starts, _, tails, _ = zip(*spans)
        latest_tails = np.maximum.accumulate(tails)
    for _, _, end, source in spans:
        preceding = bisect_right(starts, end) - 1
        if preceding >= 0 and latest_tails[preceding] > end + 1.e-8:
            continue
        quality = _quality_curve(song, np.asarray([end]))[0]
        propose(end, source, INDEPENDENCE, RELEASE, np.zeros(RELATION_DIM, dtype=np.float32),
                min(approved[source], quality) * .65)

    if not proposals:
        return fields
    # One proposal per candidate/object. Sort by strength before taking a fixed
    # capacity budget; evenly spread equivalent demonstrations over the song.
    selected = {}
    for entry in proposals:
        key = entry[:2]
        previous = selected.get(key)
        if previous is None or entry[5] > previous[5]:
            selected[key] = entry
    ordered = sorted(selected.values(), key=lambda entry: entry[:2])
    if len(ordered) > MAX_CHANGES:
        groups = np.array_split(np.arange(len(ordered)), MAX_CHANGES)
        ordered = [ordered[max(group, key=lambda index: (ordered[index][5], -abs(index - group.mean())))]
                   for group in groups]
    positions, objects, ops, relations, stamps, weights, source = zip(*ordered)
    return {
        'levare_plan_positions': torch.tensor(positions),
        'levare_plan_objects': torch.tensor(objects),
        'levare_plan_ops': torch.tensor(ops),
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

    def __init__(self, *args, preference_file=None, **kwargs):
        for policy in ('intent_policy', 'timing_recovery_policy', 'musical_context_policy'):
            kwargs[policy] = 'off'
        kwargs['reference_augmentation'] = False
        super().__init__(*args, **kwargs)
        self._plan_owners = {}
        for row, (song_index, begin) in enumerate(self.windows):
            if song_index not in self._plan_owners:
                self._plan_owners[song_index] = row
        self._teacher_cache = OrderedDict()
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

    def history_boundary(self, points, prefix_end):
        end = len(points) if prefix_end is None else prefix_end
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
        for index in nearest_first:
            length = len(self.codec.encode_points((points[index],)))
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

    def __getitem__(self, index):
        output = super().__getitem__(index)
        output['levare_edit_example'] = (index + self.training_epoch) % 8 == 0
        song_index, _ = self.windows[index]
        if song_index not in self._teacher_cache:
            from .cache import read_or_build
            song = self.songs[song_index]
            identity = (EVIDENCE_VERSION, song.chart_sha256, song.difficulty, song.audio.identity,
                        song.quality, song.learning_role) if song.chart_sha256 else None
            def build():
                return {k: v.numpy() for k, v in teacher_plan(song, output).items()}
            def valid(data):
                idx = data['levare_plan_positions']
                return (idx.ndim == 1 and len(idx) <= MAX_CHANGES and idx.dtype.kind in 'iu' and
                        (not len(idx) or (idx.min() >= 0 and idx.max() < len(output['levare_music'])))
                        and data['levare_plan_relation'].shape == (len(idx), RELATION_DIM)
                        and all(data['levare_plan_' + k].shape == idx.shape for k in
                                ('objects', 'ops', 'seconds', 'weights', 'mask')))
            values = read_or_build(self.cache_dir, SUPERVISION_VERSION, identity, build, valid)
            self._teacher_cache[song_index] = {k: torch.from_numpy(v) for k, v in values.items()}
        self._teacher_cache.move_to_end(song_index)
        if len(self._teacher_cache) > 32:
            self._teacher_cache.popitem(last=False)
        output.update(self._teacher_cache[song_index])
        output['levare_plan_owner'] = self._plan_owners[song_index] == index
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
