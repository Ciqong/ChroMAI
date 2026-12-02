"""Explicitly authorized human comparisons saved by the generation workbench."""
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from maichart.composer_v2.data import ComposerV2Song, _beats_at_seconds
from maichart.composer_v2.conditions import resolve_condition
from maichart.event_timing import EventTempo, _parse_event_metadata
from maichart.generation.sustain_state import SustainStateIndex
from maichart.maidata import decode_text_with_encoding, parse_maidata_metadata
from maichart.portable_paths import material_path
from maichart.tempo_clock import TempoClock
from maichart.training.event_dataset import numeric_level
from maichart.training.quality_annotations import audio_sha256, hash_chart


POLICY = 'levare_candidate_feedback_v3'
SCHEMA = 'composer-v2-candidate-feedback-v1'
MAX_EVENTS_PER_SIDE = 4096
MAX_WRITER_GROUPS = 4
CHOICES = ('a', 'b', 'both_good', 'both_bad')


def _file(value, name):
    path = value.get(name)
    if not isinstance(path, str) or not path:
        raise ValueError('missing_path')
    return material_path(path).resolve()


def _span(record, duration):
    if record.get('scope') == 'whole_chart':
        if 'start_sec' in record or 'end_sec' in record:
            raise ValueError('invalid_span')
        return 0., math.nextafter(duration, math.inf)
    if record.get('scope') != 'region':
        raise ValueError('invalid_scope')
    start, end = record.get('start_sec'), record.get('end_sec')
    if type(start) not in (int, float) or type(end) not in (int, float):
        raise ValueError('invalid_span')
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ValueError('invalid_span')
    return float(start), min(float(end), math.nextafter(duration, math.inf))


def _feedback_records(text):
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        lines = [line for line in text.splitlines() if line.strip()]
        records = [json.loads(line) for line in lines]
        if not records or not all(isinstance(record, dict) and 'candidates' in record for record in records):
            raise ValueError('Levare 比较反馈 JSONL 必须逐行保存比较记录')
        return records
    if isinstance(payload, dict):
        if payload.get('schema') == SCHEMA and isinstance(payload.get('records'), list):
            return payload['records']
        if 'candidates' in payload:
            return [payload]
    raise ValueError('Levare 比较反馈文件格式无效')


def _writer_targets(chart, rows, other, song, begin, stop):
    end = next((i for i, point in enumerate(chart.points) if point.beat >= begin), len(chart.points))
    targets = tuple(point for second, notes, _, _, point in rows
                    if begin <= point.beat < stop and (second, notes) not in other)
    if not targets:
        return None
    prefix = tuple(chart.points[:end])
    clock = TempoClock(chart.tempo_changes, chart.audio_first)
    if abs(clock.seconds[0] - song.clock.seconds[0]) > 1.e-9:
        return None
    if any(abs(clock.at(point.beat) - song.clock.at(point.beat)) > 1.e-8
           or abs(clock.bpm(point.beat) - song.clock.bpm(point.beat)) > 1.e-8
           for point in (*prefix, *targets)):
        return None
    return prefix, targets


def writer_batches(dataset, song, sources):
    """Build one ordinary teacher-forced batch per side from that draft's own past."""
    from maichart.composer_v2.stream_data import collate_stream

    batches = {}
    tempo = tuple(EventTempo(beat, bpm) for beat, bpm in zip(song.clock.beats, song.clock.bpms))
    for side in ('a','b'):
        value=sources.get(side)
        if value is None:
            batches[side] = None
            continue
        prefix, targets = value
        selected = []
        try:
            budget = dataset.max_tokens // 2 - 1
            for point in targets:
                tokens = len(dataset.codec.encode_points((point,)))
                if tokens > budget:
                    break
                selected.append(point)
                budget -= tokens
            if not selected:
                batches[side] = None
                continue
            # Only the recording and its clock belong to both drafts. A fresh
            # song view owns all chart-derived indices and caches by default.
            points = (*prefix, *selected)
            state = SustainStateIndex(prefix, tempo, song.clock.seconds[0]) if prefix else None
            level=sources.get('level',song.level)
            condition, known=resolve_condition(level, policy=getattr(dataset,'condition_policy','level_only_v1'),
                                               max_level=max(15.,dataset.max_condition_level))
            candidate = ComposerV2Song(song.song_id,song.source_path,song.audio_path,song.difficulty,level,
                points,song.clock,song.end_beat,condition,condition_known=known,audio=song.audio,
                summary=song.summary,stream_cache_key=song.stream_cache_key,sustain=state,
                point_beats=[point.beat for point in points])
            cursor = prefix[-1].beat if prefix else Fraction(0)
            item = dataset.build_stream(candidate, points, cursor, target=selected,
                                        _prefix_end=len(prefix), training=True, curve_teacher=False, reference_start=None)
            from maichart.composer_v2.train import _select_loss_positions
            batch = collate_stream([item])
            batch['preference_anchors']=tuple(item['anchors'])
            _select_loss_positions(batch)
            # The main batch has already encoded the recording. Don't pin and
            # transfer three copies of its full MERT and spectrogram tensors.
            for key in ('song_audio','song_semantic','song_semantic_mask','song_detail',
                        'levare_music_semantic','levare_music_semantic_mask'):
                batch.pop(key,None)
            batches[side] = batch
        except (ValueError, KeyError, OverflowError):
            # An authorized draft can use a component the training codec has
            # not seen in its earlier history. The draft judgment still applies.
            batches[side] = None
    return batches


def load_preferences(path, songs, owners, codec):
    source = Path(path).resolve()
    raw = source.read_bytes()
    records = _feedback_records(raw.decode('utf-8-sig'))
    manifest_index = {}
    for index, song in enumerate(songs):
        if index not in owners or song.learning_role != 'full' or song.audio is None:
            continue
        digest = song.audio.identity.get('audio_sha256')
        if digest:
            manifest_index.setdefault((digest, song.difficulty), index)

    @lru_cache(maxsize=None)
    def digest_audio(path):
        return audio_sha256(path)

    @lru_cache(maxsize=None)
    def read_chart(path, slot, expected_file, expected_chart):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_file:
            raise ValueError('candidate_file_changed')
        text, _ = decode_text_with_encoding(data)
        metadata = parse_maidata_metadata(text)
        if hash_chart(metadata, slot) != expected_chart:
            raise ValueError('candidate_chart_changed')
        level = next(difficulty.level for difficulty in metadata.difficulties if difficulty.index == slot)
        chart = _parse_event_metadata(metadata, slot, strict_notes=True, preserve_each_groups=True)
        return chart, numeric_level(level)

    def encode_side(chart, song, start, end):
        clock = TempoClock(chart.tempo_changes, chart.audio_first)
        rows = []
        for point in chart.points:
            second = clock.at(point.beat)
            if start <= second < end:
                tokens = codec.encode_points((point,))
                contents = tuple(tokens[tokens.index(codec.phase_id) + 2:])
                rows.append((round(second, 6), contents, tokens, second, point))
        if len(rows) > MAX_EVENTS_PER_SIDE:
            raise ValueError('comparison_too_large')
        identity = {(second, note) for second, note, _, _, _ in rows}
        return rows, identity

    accepted, writer_sources, skipped, seen_pairs = {}, {}, {}, set()
    for record in reversed(records):
        try:
            candidates = record.get('candidates') if isinstance(record, dict) else None
            if not isinstance(candidates, list) or len(candidates) != 2 or not all(isinstance(v, dict) for v in candidates):
                raise ValueError('invalid_candidates')
            a, b = candidates
            slot = a.get('difficulty_index')
            if type(slot) is not int or type(b.get('difficulty_index')) is not int or slot != b['difficulty_index']:
                raise ValueError('different_difficulty_slot')
            sha_values = {value['audio_sha256'] for value in (record, *candidates) if value.get('audio_sha256')}
            if len(sha_values) != 1:
                raise ValueError('missing_or_inconsistent_audio')
            digest, = sha_values
            song_index = manifest_index.get((digest, slot))
            if song_index is None:
                raise ValueError('not_in_training_manifest')
            if song_index in accepted:
                raise ValueError('song_comparison_cap')
            song = songs[song_index]
            start, end = _span(record, song.audio.duration_sec)
            pair = (digest, slot, start, end, tuple(sorted((a['chart_sha256'], b['chart_sha256']))))
            if pair in seen_pairs:
                raise ValueError('superseded_comparison')
            seen_pairs.add(pair)
            preferred = record.get('preferred')
            if preferred not in CHOICES:
                raise ValueError('no_preference')
            audio_paths = {_file(value, 'audio_path') for value in (record, *candidates) if value.get('audio_path')}
            if (not audio_paths or any(digest_audio(audio) != digest for audio in audio_paths)
                    or any(value.get('audio_sha256') and not value.get('audio_path') for value in (record, *candidates))):
                raise ValueError('comparison_audio_changed')
            left, right = [read_chart(_file(side, 'path'), slot, side['file_sha256'], side['chart_sha256'])
                           for side in candidates]
            if left[1] != right[1]:
                raise ValueError('different_difficulty_level')
            left_rows, left_identity = encode_side(left[0], song, start, end)
            right_rows, right_identity = encode_side(right[0], song, start, end)
            if left_identity == right_identity:
                raise ValueError('identical_region')

            def package(rows, other):
                return dict(ids=[tokens for _, _, tokens, _, _ in rows],
                            beats=_beats_at_seconds(song.clock, [value[3] for value in rows]).tolist(),
                            changed=[(second, notes) not in other for second, notes, _, _, _ in rows])

            accepted[song_index] = dict(a=package(left_rows, right_identity), b=package(right_rows, left_identity),
                                        preferred=preferred, weight=1.)
            if preferred=='both_bad':
                continue
            left_clock = TempoClock(left[0].tempo_changes, left[0].audio_first)
            right_clock = TempoClock(right[0].tempo_changes, right[0].audio_first)
            if abs(left_clock.seconds[0] - right_clock.seconds[0]) > 1.e-9:
                continue
            by_beat = {}
            for rows, other in ((left_rows, right_identity), (right_rows, left_identity)):
                for second, notes, _, _, point in rows:
                    by_beat[point.beat] = by_beat.get(point.beat, False) or (second, notes) not in other
            anchors = sorted(by_beat)
            first = next((i for i, beat in enumerate(anchors) if by_beat[beat]), len(anchors))
            if first == len(anchors):
                continue
            limit = first + 1
            while limit < len(anchors) and limit - first < MAX_WRITER_GROUPS and by_beat[anchors[limit]]:
                limit += 1
            stop = anchors[limit] if limit < len(anchors) else anchors[-1] + 1
            left_source = _writer_targets(left[0], left_rows, right_identity, song, anchors[first], stop)
            right_source = _writer_targets(right[0], right_rows, left_identity, song, anchors[first], stop)
            if left_source is not None and right_source is not None:
                writer_sources[song_index] = dict(a=left_source, b=right_source, level=left[1])
        except (OSError, ValueError, KeyError, StopIteration, TypeError, OverflowError) as exc:
            reason = str(exc)
            if not reason.isascii() or not reason.replace('_', '').isalpha():
                reason = 'unreadable_or_unsupported'
            skipped[reason] = skipped.get(reason, 0) + 1
    accepted_bytes = json.dumps(accepted, sort_keys=True, separators=(',', ':')).encode('utf-8')
    identity = dict(policy=POLICY, source_sha256=hashlib.sha256(raw).hexdigest(),
                    accepted_sha256=hashlib.sha256(accepted_bytes).hexdigest(),
                    accepted=len(accepted), writer_aligned=len(writer_sources), max_per_song=1)
    return accepted, writer_sources, identity, skipped
