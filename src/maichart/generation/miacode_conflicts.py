"""Map upstream MiaCode findings back to exact generated event children."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

from maichart.event_timing import EventPoint, EventTempo
from maichart.generation.conflict_detector import ConflictReport
from maichart.generation.event_compile import render_event_cells
from maichart.generation.miacode_native import analyze_inote, REFERENCE_COMMIT
from maichart.generation.event_quality import parse_event_notes
from maichart.generation.playability_policy import (
    apply_issue_policy,
    ignored_issue_record,
    validate_kind_modes,
    validate_tap_on_slide_threshold_ms,
)
from maichart.notes import expand_compact_taps


def _native_text(note):
    # MiaCode's lenient parser can skip compact break chords (e.g. 12b).
    # Expand only this equivalent spelling for analysis, keeping child IDs,
    # modifiers, timings and the user's exported text unchanged.
    if note.note_type == "tap":
        children = expand_compact_taps(note.raw)
        if len(children) > 1:
            lane = str(note.button if hasattr(note, "button") else note.position)
            return next(child for child in children if child[0] == lane)
    return note.raw


@lru_cache(maxsize=16)
def _analyze_exact(point_keys, tempo_keys, first, tap_on_slide_threshold_ms):
    points = [EventPoint(beat, text) for beat, text in point_keys]
    tempo = [EventTempo(beat, bpm) for beat, bpm in tempo_keys]
    parsed = parse_event_notes(points, tempo, first)
    if any(item.get("code") != "duplicate_button_head" for item in parsed.fatal_errors):
        raise ValueError("MiaCode 输入无法无损解析：" + str(parsed.fatal_errors[:3]))
    points = [EventPoint(p.beat, "/".join(_native_text(n) for n in p.notes)) for p in parsed.points]
    # Judge exactly the same cells as the exporter. The renderer already knows
    # the beat and text on each line, including empty bars and tempo changes.
    # The user-facing export still performs its independent parser roundtrip.
    _, _, _, rendered = render_event_cells(points, tempo)
    beats, cells = zip(*rendered)
    note_texts = {point.beat: point.note_text for point in points}
    return analyze_inote(
        ",\n".join(cells),
        first=first,
        tap_on_slide_threshold_ms=tap_on_slide_threshold_ms,
    ), beats, cells, note_texts


def detect_native_conflicts(points, tempo_changes, first, events, config):
    threshold_ms = validate_tap_on_slide_threshold_ms(
        getattr(config, "tap_on_slide_threshold_ms", 200.0))
    kind_modes = validate_kind_modes(getattr(config, "conflict_kind_modes", None))
    raw, beats, cells, note_texts = _analyze_exact(
        tuple((str(p.beat), p.note_text) for p in points),
        tuple((str(t.beat), float(t.bpm)) for t in tempo_changes), float(first), threshold_ms)
    by_beat = defaultdict(list)
    for event in events:
        by_beat[event.beat].append(event)

    def locate(item):
        line, col = int(item.get("line", 0)), int(item.get("col", 0))
        if not 1 <= line <= len(beats):
            return None
        candidates = by_beat.get(beats[line - 1], [])
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        # Whole raw child spans include synthetic slide heads and all branches.
        text = cells[line - 1]
        note_text = note_texts[beats[line - 1]]
        cursor = len(text) - len(note_text) if text.endswith(note_text) else 0
        note_start = cursor
        for event in candidates:
            atom = _native_text(event)
            start = text.find(atom, cursor)
            if start < 0:
                start = text.find(atom, note_start)
            if start >= 0 and start <= col - 1 < start + len(atom):
                return event
            if start >= 0:
                cursor = start + len(atom)
        return None

    # Diagnostic line/col can point at the cause; marker_key identifies the
    # affected note. Prefer that stable identity for repair, then the anchor.
    markers = {m["key"]: m for m in raw.get("markers", [])}
    for marker in raw.get("marker_states", []):
        key = marker["marker_key"]
        markers[key] = {**markers.get(key, {}), **marker}
    references = raw.get("static_references", [])
    for ref in references:
        for role in ("affected", "cause"):
            marker = ref.get(role) or {}
            if marker.get("marker_key"):
                markers[marker["marker_key"]] = marker
    issues, ignored, unmapped, seen = [], [], [], set()
    touch_policy = getattr(config, "touch_reachability_policy", "off")
    touch_diagnostics = []
    if touch_policy != "off":
        from maichart.generation.muri.touch_reachability import (
            DEFAULT_COHOLD_RADIUS,
            detect_touch_reachability_conflicts,
        )
        touch_diagnostics = detect_touch_reachability_conflicts(
            raw.get("markers", []),
            policy=touch_policy,
            cohold_radius=float(getattr(config, "touch_cohold_radius", DEFAULT_COHOLD_RADIUS)),
        )
    diagnostics = [*raw.get("diagnostics", []), *touch_diagnostics]
    findings = [(d, "runtime") for d in diagnostics]
    findings += [({**ref, **ref.get("affected", {}),
                  "detail": f"MiaCode {ref['kind']} 判定区参考"}, "static") for ref in references]
    # A static reference may carry the stronger Muri level even when the
    # runtime diagnostic for the same marker was only a Warning.  Process
    # stronger findings first so deduplication cannot hide that evidence.
    findings.sort(key=lambda item: item[0].get("alert_level") != "Muri")
    for finding, stage in findings:
        hard = finding.get("alert_level") == "Muri"
        if hard and not getattr(config, "detect_hard_conflicts", True) or not hard and not getattr(config, "detect_soft_conflicts", False):
            continue
        key = finding.get("marker_key", "")
        kind = finding["kind"]
        marker = markers.get(key) or finding
        affected = locate(marker)
        anchor = locate(finding)
        cause = locate(finding.get("cause") or {})
        notes_by_source = {}
        for event in (affected, anchor, cause):
            if event is not None:
                notes_by_source.setdefault(event.source_id, event)
        # Keep runtime and static evidence in raw; avoid counting/repairing the
        # same note+kind twice just because both stages detected it.
        identity = (kind, affected.source_id if affected else key)
        if kind == "TouchMultiAction":
            for source in finding.get("sources", []):
                event = locate(markers.get(source.get("marker_key")) or source)
                if event is None:
                    unmapped.append({"kind": kind, "reason": "native_conflict_source_unmapped",
                                     "marker_key": source.get("marker_key"),
                                     "line": source.get("line"), "col": source.get("col")})
                else:
                    notes_by_source.setdefault(event.source_id, event)
            # The same affected note can participate in distinct action groups.
            if notes_by_source:
                identity = (kind, tuple(sorted(notes_by_source)))
        if identity in seen:
            continue
        seen.add(identity)
        notes = list(notes_by_source.values())
        if not notes:
            unmapped.append({"kind": kind, "line": finding.get("line"), "col": finding.get("col")})
        target = None
        if hard and affected is not None and not affected.protected and kind != "MultiTouch":
            target = affected.source_id
        issue = ConflictReport(True, "miacode_" + kind,
            float(finding.get("second", 0)), notes, "hard" if hard else "soft",
            finding.get("detail") or f"MiaCode {kind}", target,
            evidence=f"miacode_{stage}:{REFERENCE_COMMIT}")
        if apply_issue_policy(issue, kind_modes) is None:
            ignored.append(ignored_issue_record(issue))
        else:
            issues.append(issue)
    represented = {event.source_id for marker in raw.get("markers", [])
                   if (event := locate(marker)) is not None}
    for event in events:
        if event.source_id not in represented:
            unmapped.append({"source": list(event.source_id), "raw": event.raw,
                             "reason": "native_parser_missing_note"})
    sustained_by_source = {}
    for marker in raw.get("markers", []):
        marker_type = str(marker.get("type", "")).lower()
        if marker_type not in {"hold", "touch_hold", "slide", "wifi"}:
            continue
        event = locate(marker)
        if event is None:
            continue
        source = tuple(event.source_id)
        start = float(marker.get("second", event.time))
        end_value = marker.get("end_second")
        try:
            end = float(end_value) if end_value is not None else start
        except (TypeError, ValueError):
            end = start
        if end < start:
            end = start
        current = sustained_by_source.get(source)
        if current is None or end > current["end_sec"]:
            sustained_by_source[source] = {
                "source_id": list(source),
                "note_type": marker_type,
                "start_sec": start,
                "trace_start_sec": marker.get("slide_trace_second"),
                "end_sec": end,
            }
    errors = list(raw.get("parse", {}).get("errors", []))
    if any(item.get("reason") == "native_parser_missing_note" for item in unmapped):
        errors.append({"message": "MiaCode 未完整解析输入音符，不能判为检测通过"})
    if not raw.get("ok") and not errors:
        errors.append({"message": "MiaCode parser did not complete"})
    coverage = {"status": "partial" if errors or unmapped else "engine_reference",
                "engine": raw["engine"], "implementation": "python", "reference": REFERENCE_COMMIT,
                "in_process": True, "dynamic_dependency": False, "unsupported": unmapped, "parse_errors": errors,
                "elapsed_sec": raw["elapsed_sec"], "engine_reference_only": True,
                "playable_verified": False,
                "ignored": ignored,
                "tap_on_slide_threshold_ms": threshold_ms,
                "sustained_actions": list(sustained_by_source.values()),
                "limitations": ["使用 MiaCode 判定区、Slide/Wifi、Touch 联动与动作参考的 Python 移植；仍不等同于实机玩家认证。"]}
    # Compact diagnostic evidence keeps window reports small; detailed runtime
    # marker states remain available through analyze_maidata for investigations.
    coverage["diagnostics"] = diagnostics
    coverage["static_references"] = references
    return issues, coverage
