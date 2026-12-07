"""Dependency-light localhost WebUI for preprocessing, training, and generation."""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from email.parser import BytesParser
from email.policy import default as email_default
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Sequence
from urllib.parse import parse_qs, quote, urlparse

from maichart.generation.conditions import CONDITION_KEYS, GENERATION_DEFAULTS, GENERATION_SAMPLING_DEFAULTS
from maichart.generation.music_plan import MUSIC_STRUCTURE_V3_PROFILE, is_music_structure
from maichart.generation.model_compatibility import COMPOSER_V2_SCHEMAS, checkpoint_capabilities
from maichart.generation.miacode_native import engine_status
from maichart.generation.timeline import serialize_tempo_map, tempo_map_fingerprint
from maichart.generation.model import AUDIO_FEATURE_KEYS
from maichart.training.checkpoints import (
    checkpoint_contract,
    checkpoint_kind,
    checkpoint_model_config,
    compare_checkpoint_contract,
    load_checkpoint,
)
from maichart.training.frame_label_codec import DEFAULT_NOTE_TYPES
from maichart.training.dataset_catalog import assert_no_validation_overlap
from maichart.training.event_input_policy import resolve_input_policies
from maichart.training.action_state_policy import resolve_action_state_profile
from maichart.generation.event_ctx import FRESH_CONTEXT_TOKENS
from maichart.webui.dataset_api import DatasetAPI
from maichart.webui.composer_api import GENERATION_CONTRACT as COMPOSER_GENERATION_CONTRACT
from maichart.webui.quality_api import (
    QualityAPI,
    quality_audio,
    quality_catalog,
    quality_detail,
    quality_preview,
    quality_save,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STATIC_ROOT = Path(__file__).resolve().parent / "static"
WEBUI_ROOT = PROJECT_ROOT / "webui_workspace"
UPLOAD_ROOT = WEBUI_ROOT / "uploads"
DATASET_ROOT = WEBUI_ROOT / "datasets"
CONDITION_ROOT = WEBUI_ROOT / "conditions"
GENERATED_ROOT = WEBUI_ROOT / "generated"
INTENSITY_ROOT = WEBUI_ROOT / "intensity_curves"
# Run plans for the one-click preprocessing+training path.
PLAN_ROOT = WEBUI_ROOT / "plans"
# Every task's full log is appended here, one file per run, plus a sidecar JSON
# with status/argv/exit code.  The in-memory ring keeps only the last 300 lines
# for the live view; disk keeps everything, so a finished (or crashed) run can
# still be read after the interface is restarted.
LOG_ROOT = WEBUI_ROOT / "logs"
# Keep the log directory bounded: oldest runs are pruned first, whole runs at a
# time so a log never loses its sidecar.
LOG_KEEP_FILES = 400
LOG_KEEP_BYTES = 2 * 1024 * 1024 * 1024
# Uploads are streamed straight to disk, so this limit only guards against
# runaway requests rather than memory; it no longer forces users to split a
# large training ZIP into pieces.
MAX_UPLOAD_BYTES = 20 * 1024 * 1024 * 1024
EVENT_CHECKPOINT_SCHEMA = "maichart-event-generator-checkpoint-v1"
EVENT_MODEL_FAMILY = "event_v1"
EVENT_CTX_MODEL_FAMILY = "event_ctx_v1"
EVENT_FAMILIES = frozenset({EVENT_MODEL_FAMILY, EVENT_CTX_MODEL_FAMILY})
ONSET_PROFILES = frozenset({"auto", "none", "chart_onsets_v1"})
LEGACY_MODEL_FAMILY = "legacy_frame_v2"
COMPOSER_MODEL_FAMILY = "chart_composer_v1"
for _directory in (UPLOAD_ROOT, DATASET_ROOT, CONDITION_ROOT, GENERATED_ROOT):
    _directory.mkdir(parents=True, exist_ok=True)


@dataclass
class TaskState:
    task_id: str
    kind: str
    status: str = "queued"
    progress: float = 0.0
    message: str = "等待启动"
    logs: list[str] = field(default_factory=list)
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    cancel_requested: bool = False
    cancel_pending: bool = False
    cancel_error: str | None = None
    process: subprocess.Popen[str] | None = field(default=None, repr=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # Persistence: the full log lives on disk, the in-memory list stays a ring.
    argv: list[str] = field(default_factory=list)
    log_path: Path | None = None
    started_at: str = ""
    ended_at: str = ""
    exit_code: int | None = None
    _handle: Any = field(default=None, repr=False, compare=False)

    def log(self, text: str) -> None:
        line = text.rstrip("\r\n")
        if not line:
            return
        # Parse the raw stream first: progress detection keys on the original
        # format, then the stored line gains a wall-clock prefix so the UI log
        # doubles as a timeline.
        stamp = time.strftime("%H:%M:%S")
        with self.lock:
            self.message = line[-240:]
            if self.kind.startswith('form_'):
                from maichart.webui.form_api import update_form_progress
                update_form_progress(self, line)
            elif self.kind == 'chart_stream_train':
                from maichart.webui.stream_api import update_stream_progress
                update_stream_progress(self, line)
            elif self.kind.startswith(('composer_','review_bundle_')) or self.kind in ('candidate_scan','candidate_budget'):
                _update_composer_progress(self, line)
            epoch_match = re.search(r"epoch=(\d+)", line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
                self.result["last_epoch"] = current_epoch
                target_epoch = self.result.get("epoch_target")
                if target_epoch:
                    self.result["epoch_progress"] = min(1.0, current_epoch / int(target_epoch))
            display_line = line
            if self.kind == 'composer_v2_generate':
                from maichart.composer_v2.generation_progress import readable_line
                display_line = readable_line(line)
            elif self.kind.startswith('review_bundle_') and line.startswith('review_bundle '):
                display_line=self.message
            self.logs.append(f"[{stamp}] {display_line}")
            # The in-memory ring drops old lines; the file keeps them all.
            self.logs = self.logs[-300:]
            handle = self._handle
            if handle is not None and not getattr(handle, "closed", False):
                try:
                    handle.write(f"[{stamp}] {line}\n")
                except (OSError, ValueError):
                    self._handle = None  # disk problem: keep the run, lose the file

    def to_dict(self, *, summary=False) -> dict[str, Any]:
        with self.lock:
            result = dict(self.result)
            report = result.get('composer_v2_report')
            if summary and isinstance(report, dict):
                fields = ('timing', 'seed', 'candidates', 'sampling_policy', 'recovery_budget_scope',
                          'recovery_budget', 'rollback_windows', 'accepted_with_conflicts_count', 'conflict_report')
                brief = {k: report[k] for k in fields if k in report}
                for key, names in (('phrase_search', ('ranking_policy', 'rank_policy')),
                                   ('phrase_intent', ('status', 'requested', 'max_logit_shift', 'active_operations', 'learned_status', 'temperature', 'top_p')),
                                   ('levare_review', ('status', 'accepted_transactions')),
                                   ('music_gap_recovery', ('count',)),
                                   ('rhythm_structure', ('context_refreshes', 'refreshes_with_reference', 'mean_reference_score'))):
                    if isinstance(report.get(key), dict):
                        brief[key] = {k: report[key][k] for k in names if k in report[key]}
                for key in ('rollbacks', 'duration_repairs'):
                    brief[key + '_count'] = len(report.get(key) or ())
                result['composer_v2_report'] = brief
            if self.kind == 'composer_v2_generate' and self.status == 'running':
                from maichart.composer_v2.generation_progress import suspected_stalls
                result['composer_v2_generation_stalls'] = suspected_stalls(result)
            return {
                "task_id": self.task_id,
                "kind": self.kind,
                "status": self.status,
                "cancel_requested": self.cancel_requested,
                "cancel_pending": self.cancel_pending,
                "cancel_error": self.cancel_error,
                "cancel_retryable": self.status == "cancelling" and bool(self.cancel_error) and not self.cancel_pending,
                "progress": self.progress,
                "message": self.message,
                "logs": list(self.logs),
                "result": result,
                "error": self.error,
            }


TASKS: dict[str, TaskState] = {}
TASKS_LOCK = threading.Lock()
_QUALITY_API = QualityAPI()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open-browser", action="store_true", help="Open the local WebUI after the server binds")
    parser.add_argument('--dependency-profile',choices=('composer-v2','basic'),default='composer-v2')
    parser.add_argument('--check',action='store_true',help='Check this interpreter without starting the server')
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    from .startup_check import main as check_environment
    checked=check_environment(['--profile',args.dependency_profile])
    if checked or args.check:return checked
    try:
        server = ThreadingHTTPServer((args.host, args.port), WebUIHandler)
    except OSError as exc:
        import errno
        if exc.errno == errno.EADDRINUSE or getattr(exc, 'winerror', None) == 10048:
            print(f'Port {args.port} is already in use. Open the existing WebUI or pick another port, for example START_WEBUI.bat --port 7861.', file=sys.stderr, flush=True)
        else:
            print(f'Could not listen on {args.host}:{args.port}. Check the address, port and Windows permissions. {exc}', file=sys.stderr, flush=True)
        return 1
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"ChroMAI WebUI: {url}", flush=True)
    print(f"workspace: {WEBUI_ROOT}", flush=True)
    if args.open_browser:
        threading.Thread(target=_open_start_page, args=(url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _open_start_page(url):
    import webbrowser

    try:
        if webbrowser.open(url):
            return
    except (OSError, webbrowser.Error):
        pass
    print(f'Could not open the browser. Open {url} manually.', file=sys.stderr, flush=True)


class WebUIHandler(BaseHTTPRequestHandler):
    server_version = "maichart-webui/0.1"

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        parsed = urlparse(self.path)
        if parsed.path == "/":
            return self._serve_static("index.html")
        if parsed.path == "/form-lab":
            return self._serve_static("form_lab.html")
        if parsed.path == "/composer":
            return self._serve_static("composer.html")
        if parsed.path in {"/app.js", "/v2_intensity.js", "/chart_preview.js", "/candidate_feedback.js", "/review_exchange.js", "/styles.css", "/workspace.js", "/workspace.css",
                           "/workspace_logs.js", "/workspace_logs.css", "/form_lab.js", "/form_lab.css",
                           "/composer.js", "/composer.css", "/reference_tempo.js",
                           "/generation_queue.js", "/generation_queue.css"}:
            return self._serve_static(parsed.path.lstrip("/"))
        if parsed.path == '/api/composer-v2/generation_queue':
            from maichart.webui import generation_queue
            queue_id = parse_qs(parsed.query).get('id', [''])[0]
            state = generation_queue.status(queue_id, runtime=sys.modules[__name__])
            return self._json_response(state if state is not None else {'error': '批量任务不存在'},
                                       HTTPStatus.OK if state is not None else HTTPStatus.NOT_FOUND)
        if parsed.path.startswith('/miaview/') or parsed.path.startswith('/api/preview/'):
            return self._chart_preview(parsed)
        if parsed.path == "/api/status":
            summary = parse_qs(parsed.query).get('summary') == ['1']
            return self._json_response(
                {
                    "workspace": str(WEBUI_ROOT),
                    "project_root": str(PROJECT_ROOT),
                    "stream_generation_contract": "chart_stream_quality_controls_v8",
                    "capabilities": {"event_set_stream": True,
                                     "event_set_resume_lr_reset": True,
                                     "event_set_sparse_timing": "supervised_queries_v1",
                                     "event_set_runtime": "state_phrase_joint_retry_v1",
                                     "event_set_landing_contract": "aligned_selected_family_v1",
                                     "event_set_shared_continuation_contract": "causal_correspondence_v1",
                                     "event_set_automatic_holdout": True},
                    "training_capabilities": {"independent_touch_oversample": True,
                                              "stream_grounded_context": "causal_audio_v1",
                                              "stream_training_runtime": "resident_pipeline_v3",
                                              "stream_cycle_exit_normalization": "main_valid_tokens_v1",
                                              "stream_motor_contract": "causal_hands_v1",
                                              "stream_runtime_optimization": "native_hand_pipeline_v3",
                                              "stream_continuation": "overlap_v1",
                                              "versioned_input_policies": True,
                                              "sustained_action_training": True,
                                              "fine_rhythm_oversample": True,
                                              "quality_training_capability": True,
                                              "local_onset_training": True,
                                              "event_learning_rate_control": True,
                                              "multi_dataset_training": True,
                                              "composer_training": True,
                                              "composer_v2_training": True,
                                              "levare_v1_training": True,
                                              "levare_v1_generation": True,
                                              "candidate_pools": True,
                                              "candidate_chart_review": True,
                                              'candidate_review_filters': True,
                                              'review_bundles': True,
                                              "composer_v2_generation": True,
                                              "composer_v2_batch_generation": True,
                                              "composer_v2_parallel_generation": True,
                                              "composer_v2_cpu_auto_threads": True,
                                              "composer_v2_probability_audit": True,
                                              "composer_v2_api_contract": "composer_v2_continuous_events_v3",
                                              "composer_v2_split_sampling": True,
                                              "composer_v2_phrase_search": True,
                                              "composer_v2_music_context": True,
                                              "composer_v2_musical_context": True,
                                              "composer_v2_joint_development": True,
                                              "composer_v2_onset_readout": True,
                                              "composer_v2_rhythm_structure": True,
                                              "composer_v2_rhythm_evidence_v2": True,
                                              "composer_v2_intensity_curve": True,
                                              "composer_v2_editor_media": True,
                                              "composer_v2_quality_evaluation": True,
                                              "composer_v2_reference_selection": True,
                                              "composer_v2_reference_strength": True,
                                              "composer_v2_recent_configuration_strength": True,
                                              "composer_v2_tail_guard": True,
                                              "composer_v2_variable_tempo": True,
                                              "composer_v2_local_tempo": True,
                                              "composer_v2_exhaustion_policy": True,
                                              "composer_v2_memory_budgets": True,
                                              "composer_v2_activation_checkpointing": True,
                                              "composer_v2_training_window_events": True,
                                              "composer_v2_timing_recovery": True,
                                              "composer_v2_reviewed_reference_policy": True,
                                              "composer_v2_phrase_rank_policy": True,
                                              "composer_v2_motion_writing": True,
                                              "composer_v2_spatial_policy": True,
                                              "composer_v2_hand_plan": True,
                                              "composer_v2_hand_memory": True,
                                              "composer_v2_phrase_intent": True,
                                              "levare_phrase_codes": True,
                                              "composer_v2_radar_style_guidance": True,
                                              "composer_v2_eos_suppression": True,
                                              "composer_v2_music_gap_recovery": True,
                                              "composer_v2_timing_calibration": True,
                                              "composer_v2_feasibility_options": True,
                                              "composer_v2_auto_quality": True,
                                              "composer_v2_difficulty_selection": True,
                                              "composer_v2_combined_difficulty_filters": True,
                                              "composer_v2_chartgate": True,
                                              "composer_v2_full_input_batching": True,
                                              "composer_v2_local_audio_sharing": True,
                                              "composer_v2_attention_projection_packing": True,
                                              "composer_v2_decoder_flash_attention": True,
                                              "composer_v2_auto_quality_audit": True,
                                              "materials_workflow_review": True,
                                              "composer_v2_training_source_preview": True,
                                              "composer_v2_per_source_auto_quality": True,
                                              "candidate_pool_auto_screen": True,
                                              "composer_phrase_contract": "phrase_modes_v1",
                                              "composer_process_prefetch": True,
                                              "composer_detail_compute": "packed_v1",
                                              "composer_event_set_rebatch": True,
                                              "composer_song_style_contract": "masked_joint_response_v1",
                                              "composer_training_runtime": "music_context_shared_slots_v2",
                                              "composer_training_controls": "causal_motif_runtime_controls_v11_fresh_training_defaults",
                                              "composer_learning_rate_schedule": "optimizer_updates_v1",
                                              "composer_structure_context": "metrical_context_v2",
                                              "composer_scheme_abc": "horizon_grouped_condition_v1",
                                              "composer_contact_budget": "conservative_groups_v1",
                                              "composer_generation": True},
                    "intensity_curve_capability": True,
                    'composer_generation_contract':COMPOSER_GENERATION_CONTRACT,
                    "music_structure_capability": True,
                    "density_feedback_capability": True,
                    "playability_engine": engine_status(),
                    "playability_policy_version": 3,
                    "tasks": [_task.to_dict(summary=summary) for _task in _all_tasks()],
                    "datasets": _uploaded_datasets(),
                    "extractions": {key: dict(value) for key, value in _EXTRACTIONS.items()},
                }
            )
        if parsed.path == "/api/logs":
            # Persisted run logs survive an interface restart and are never
            # truncated to the 300-line live ring.
            return self._json_response({
                "logs": _persisted_logs(limit=int(parse_qs(parsed.query).get("limit", ["100"])[0] or 100)),
                "root": str(LOG_ROOT),
            })
        if parsed.path == "/api/task":
            task_id = parse_qs(parsed.query).get("id", [""])[0]
            task = _get_task(task_id)
            if task is None:
                from maichart.webui.chart_preview import historical_task
                try:
                    value = historical_task(task_id, project=PROJECT_ROOT, log_root=LOG_ROOT)
                except (OSError, ValueError):
                    return self._json_response({"error": "任务不存在"}, HTTPStatus.NOT_FOUND)
                return self._json_response(value)
            return self._json_response(task.to_dict())
        if parsed.path.startswith("/api/tasks/"):
            task_id = parsed.path.rsplit("/", 1)[-1]
            task = _get_task(task_id)
            if task is None:
                return self._json_response({"error": "任务不存在"}, HTTPStatus.NOT_FOUND)
            return self._json_response(task.to_dict())
        if parsed.path == "/api/download":
            return self._download(parse_qs(parsed.query).get("path", [""])[0])
        if parsed.path == "/api/intensity/audio":
            return self._intensity_audio(parse_qs(parsed.query).get("id", [""])[0])
        if parsed.path == "/api/quality/audio":
            return self._quality_audio(parse_qs(parsed.query), send_body=True)
        self._json_response({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        parsed = urlparse(self.path)
        try:
            if parsed.path == '/api/preview/install':
                from maichart.webui import preview_assets
                if self.headers.get('Origin') and urlparse(self.headers['Origin']).netloc!=self.headers.get('Host'):
                    raise ValueError('不允许跨站启动播放器安装')
                self._json_body()
                preview_assets.start_install(WEBUI_ROOT/'preview_runtime'/'miaview')
                return self._json_response(preview_assets.status(WEBUI_ROOT/'preview_runtime'/'miaview'))
            if parsed.path.startswith(("/api/composer-v2/", "/api/composer_v2/")):
                from maichart.webui import composer_v2_api
                payload = self._json_body()
                operation = parsed.path.rsplit("/", 1)[-1]
                if operation == "reference_tempo":
                    from maichart.webui.reference_tempo import read_reference_tempo
                    return self._json_response(read_reference_tempo(payload))
                if operation == "inspect": return composer_v2_api.inspect(self, payload)
                if operation == "estimate_parameters": return composer_v2_api.estimate_parameters(self, payload)
                if operation == "estimate_resources": return composer_v2_api.estimate_resources(self, payload)
                if operation == "train": return composer_v2_api.start_train(self, payload, runtime=sys.modules[__name__])
                if operation == "chartgate_setup": return composer_v2_api.start_chartgate_setup(self, payload, runtime=sys.modules[__name__])
                if operation == "generate": return composer_v2_api.start_generate(self, payload, runtime=sys.modules[__name__])
                if operation in ('generation_queue_preview', 'generation_queue'):
                    from maichart.webui import generation_queue
                    action = generation_queue.preview if operation.endswith('_preview') else generation_queue.start
                    return action(self, payload, runtime=sys.modules[__name__])
                if operation == "curve": return composer_v2_api.start_curve(self, payload, runtime=sys.modules[__name__])
                if operation == "media": return composer_v2_api.start_media(self, payload, runtime=sys.modules[__name__])
                if operation == "evaluate": return composer_v2_api.start_evaluate(self, payload, runtime=sys.modules[__name__])
                if operation == "candidate_audit": return composer_v2_api.start_candidate_audit(self, payload, runtime=sys.modules[__name__])
                if operation == "auto_quality_audit": return composer_v2_api.start_auto_quality_audit(self, payload, runtime=sys.modules[__name__])
                if operation == "auto_quality_status": return composer_v2_api.auto_quality_status(self, payload, runtime=sys.modules[__name__])
                return self._json_response({"error": "未知 Composer v2 操作"}, HTTPStatus.NOT_FOUND)
            if parsed.path.startswith("/api/composer/"):
                from maichart.webui import composer_api
                operation = parsed.path.rsplit("/", 1)[-1]
                payload = self._json_body()
                if operation == "train":
                    return composer_api.start_train(self, payload, runtime=sys.modules[__name__])
                if operation == "generate":
                    return composer_api.start_generate(self, payload, runtime=sys.modules[__name__])
                if operation == "inspect":
                    return composer_api.inspect(self, payload)
                return self._json_response({"error": "未知 composer 操作"}, HTTPStatus.NOT_FOUND)
            if parsed.path.startswith("/api/form/"):
                from maichart.webui.form_api import start_form_task
                return start_form_task(self, parsed.path.rsplit("/",1)[-1], self._json_body(),
                                       runtime=sys.modules[__name__])
            if parsed.path.startswith('/api/candidates/'):
                from maichart.webui import candidate_api
                status, result = candidate_api.post(parsed.path, self._json_body(), runtime=sys.modules[__name__])
                return self._json_response(result, HTTPStatus(status))
            if parsed.path.startswith('/api/review-bundles/'):
                from maichart.webui import review_bundle_api
                status,result=review_bundle_api.post(parsed.path,self._json_body(),runtime=sys.modules[__name__])
                return self._json_response(result,HTTPStatus(status))
            if parsed.path.startswith('/api/chart-stream/'):
                from maichart.webui.stream_api import start
                return start(self, parsed.path.rsplit('/', 1)[-1], self._json_body(), runtime=sys.modules[__name__])
            if parsed.path == "/api/upload":
                return self._upload()
            if parsed.path == "/api/audio/metadata":
                return self._audio_metadata(self._json_body())
            if parsed.path == "/api/generate":
                return self._start_generate(self._json_body())
            if parsed.path == "/api/intensity/analyze":
                return self._start_intensity_analysis(self._json_body())
            if parsed.path.startswith("/api/quality/"):
                status, result = _QUALITY_API.post(parsed.path, self._json_body())
                return self._json_response(result, HTTPStatus(status))
            if parsed.path.startswith("/api/datasets/"):
                status, result = _dataset_api().post(parsed.path, self._json_body())
                return self._json_response(result, HTTPStatus(status))
            if parsed.path == "/api/preprocess":
                return self._start_preprocess(self._json_body())
            if parsed.path == "/api/train":
                return self._start_train(self._json_body())
            if parsed.path == "/api/gold/build":
                return self._start_gold_build(self._json_body())
            if parsed.path == "/api/gold/designers":
                return self._gold_designers(self._json_body())
            if parsed.path == "/api/gold/scan":
                return self._gold_scan(self._json_body())
            if parsed.path == "/api/acceptance/evaluate":
                return self._start_acceptance(self._json_body())
            if parsed.path == "/api/checkpoint/inspect":
                return self._inspect_checkpoint(self._json_body())
            if parsed.path == "/api/inspect-manifest":
                return self._inspect_manifest(self._json_body())
            if parsed.path == "/api/cancel":
                return self._cancel_task(self._json_body())
            self._json_response({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except (ValueError, OSError, KeyError) as exc:
            self._json_response({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001 - return a usable local error
            self._json_response({"error": f"服务器错误: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _quality_audio(self, query: dict[str, list[str]], *, send_body: bool) -> None:
        status, headers, path, byte_range = quality_audio(
            query, method="GET" if send_body else "HEAD", range_header=self.headers.get("Range"),
        )
        if path is None or byte_range is None:
            return self._json_response({"error": "谱面音频不可用"}, HTTPStatus(status))
        start, end = byte_range
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        if not send_body:
            return
        try:
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = end - start + 1
                while remaining:
                    block = handle.read(min(1024 * 1024, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _start_intensity_analysis(self, payload: dict[str, Any]) -> None:
        audio = _required_path(payload.get("audio"), "分析音频", must_exist=True)
        source = str(payload.get("curve_source", "audio"))
        if source not in {"auto", "audio", "model"}:
            raise ValueError("曲线来源只能是 auto、audio 或 model")
        checkpoint_path = (_required_path(payload["checkpoint"], "曲线规划 checkpoint", must_exist=True)
                           if source != "audio" and payload.get("checkpoint") else None)
        if source == "model" and checkpoint_path is None:
            raise ValueError("模型预测曲线需要选择支持曲线预测的 event、song_form、chart_stream 或 chart_composer checkpoint")
        def number(key,default,allow_auto=False):
            raw=payload.get(key,default)
            if raw is None or raw=='':return None if allow_auto else float(default)
            if isinstance(raw,bool):raise ValueError(f'{key} 必须是数值')
            try:return float(raw)
            except (TypeError,ValueError) as exc:raise ValueError(f'{key} 必须是数值') from exc
        resolution = number('resolution_sec',2.)
        context = number('local_context_sec',12.)
        # Explicit null means automatic phase; a manual zero remains zero.
        requested_first = number('first',0.,allow_auto=True)
        tempo_mode = str(payload.get("tempo_mode") or "constant").strip().lower()
        explicit_tempo_map = (serialize_tempo_map(payload["tempo_map"])
                              if payload.get("tempo_map") is not None else None)
        from maichart.form.timing import normalize_meter_map
        try:
            meter_map = [meter.to_dict() for meter in normalize_meter_map(payload.get("meter_map"))]
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"拍号表无效：{exc}") from exc
        tempo_map_hash = tempo_map_fingerprint(explicit_tempo_map)
        if not math.isfinite(resolution) or not 0.5 <= resolution <= 16:
            raise ValueError("曲线时间间隔必须在 0.5–16 秒之间")
        if not math.isfinite(context) or not 2 <= context <= 120:
            raise ValueError("局部比较范围必须在 2–120 秒之间")
        if requested_first is not None and not math.isfinite(requested_first):
            raise ValueError("首拍偏移必须是有限值")
        if tempo_mode not in {"auto", "constant"}:
            raise ValueError("tempo-mode 只能是 auto 或 constant")
        if payload.get("bpm") not in {None, ""}:
            supplied_bpm = float(payload["bpm"])
            if not math.isfinite(supplied_bpm) or supplied_bpm <= 0:
                raise ValueError("BPM 必须是正的有限值")
        task = _create_task("intensity")
        task.result["audio"] = str(audio)
        task.result["audio_preview_url"] = f"/api/intensity/audio?id={task.task_id}"

        def worker() -> None:
            first=requested_first
            resolved_timing=None
            _open_task_log(task, ["intensity_analyze", str(audio),
                                  f"resolution_sec={resolution}", f"local_context_sec={context}"])
            with task.lock:
                if task.cancel_requested:
                    _finish_cancelled_unlocked(task)
                    return
                task.status = "running"
                task.message = "正在分析节奏、频谱、和声变化和局部段落张力"
            try:
                from maichart.generation.music_intensity import generate_intensity_profile
                selected_source = source
                checkpoint_data = (_load_checkpoint_payload(checkpoint_path)
                                   if checkpoint_path and source != 'audio' else {})
                checkpoint_family = (_checkpoint_model_family(checkpoint_data)
                                     if checkpoint_data else None)
                if selected_source == "auto":
                    profile_name = checkpoint_data.get("model_config", {}).get("planner_profile")
                    selected_source = ("model" if checkpoint_family in {"song_form_v1", "song_form_v2", "chart_stream_v1"} or (checkpoint_family == COMPOSER_MODEL_FAMILY and checkpoint_data.get("model_config", {}).get("architecture_profile") in {"audio_workload_v1", "music_context_v2", "audio_grounded_v3", "event_set_stream_v1"})
                                       or (checkpoint_family in EVENT_FAMILIES and is_music_structure(str(profile_name or "")))
                                       else "audio")
                if _finish_if_cancelled(task):
                    return
                if first is None:
                    from maichart.composer_v2.defaults import DEFAULT_TEMPO_DETECTION
                    from maichart.composer_v2.tempo import resolve_timing
                    _,first,resolved_timing=resolve_timing(audio,
                        payload.get('cache_dir') or str(PROJECT_ROOT/'cache'/'chart_composer_v2'),
                        bpm=payload.get('bpm') or None,first=None,tempo_map=explicit_tempo_map,
                        tempo_detection=payload.get('tempo_detection') or DEFAULT_TEMPO_DETECTION,device='cpu')
                if selected_source == "model":
                    if checkpoint_family == COMPOSER_MODEL_FAMILY:
                        from maichart.composer.curve import generate_learned_profile
                        from maichart.composer.generation_settings import resolve_condition
                        condition_file = (_required_path(payload['condition_file'], 'Composer 条件文件', must_exist=True)
                                          if payload.get('condition_file') else None)
                        condition, condition_source = resolve_condition(
                            float(payload.get('level', 13.)), payload.get('condition'), condition_file)
                        profile = generate_learned_profile(
                            audio, checkpoint_path, resolution_sec=resolution,
                            local_context_sec=context, condition=condition, level=condition.level,
                            bpm=payload.get('bpm') or None, first=first, tempo_mode=tempo_mode,
                            tempo_map=explicit_tempo_map, meter_map=meter_map, device='cpu')
                        task.result['condition_source'] = condition_source
                    elif checkpoint_family == 'chart_stream_v1':
                        from maichart.stream.curve import generate_learned_profile
                        profile = generate_learned_profile(
                            audio, checkpoint_path, resolution_sec=resolution,
                            condition=payload.get("condition"), bpm=payload.get("bpm") or None,
                            first=first, tempo_map=explicit_tempo_map,
                            meter_map=meter_map, device="cpu")
                        condition_source = checkpoint_family
                        task.result["condition_source"] = condition_source
                    elif checkpoint_family in {"song_form_v1", "song_form_v2"}:
                        from maichart.form.curve import generate_learned_profile
                        profile = generate_learned_profile(
                            audio, checkpoint_path, resolution_sec=resolution,
                            local_context_sec=context, condition=payload.get("condition"),
                            bpm=payload.get("bpm") or None, first=first,
                            tempo_mode=tempo_mode, tempo_map=explicit_tempo_map,
                            meter_map=meter_map, device="cpu")
                        condition_source = checkpoint_family
                        task.result["condition_source"] = condition_source
                    else:
                        if checkpoint_family not in EVENT_FAMILIES:
                            raise ValueError(f'模型族 {checkpoint_family or "unknown"} 不支持模型强度曲线预测；请选择 audio 音频参考。')
                        from maichart.generation.learned_curve import generate_learned_profile
                        from maichart.generation.event_cli import resolve_generation_condition
                        condition, condition_source = resolve_generation_condition(
                            level=float(payload.get("level", GENERATION_DEFAULTS["level"])),
                            condition_data=payload.get("condition"),
                            condition_profile=_resolve_condition_profile(payload),
                            contract_params=(checkpoint_data.get("data_contract", {}).get("condition_params") or {}),
                        )
                        profile = generate_learned_profile(
                            audio, checkpoint_path, resolution_sec=resolution, local_context_sec=context,
                            condition=condition, bpm=payload.get("bpm"),
                            first=first, tempo_mode=tempo_mode, tempo_map=explicit_tempo_map,
                            device="cpu")
                        task.result["condition_source"] = condition_source
                else:
                    profile = generate_intensity_profile(audio, resolution_sec=resolution,
                                                         local_context_sec=context)
                if _finish_if_cancelled(task):
                    return
                profile["explicit_tempo_map"] = explicit_tempo_map
                profile["tempo_map_sha256"] = tempo_map_hash
                profile["tempo_mode"] = tempo_mode
                profile["first"] = first
                profile['first_auto']=requested_first is None
                if resolved_timing is not None:profile['timing']=resolved_timing
                profile["meter_map"] = meter_map
                profile["bpm_input"] = (float(payload["bpm"])
                                        if payload.get("bpm") not in {None, ""} else None)
                if selected_source != "model":
                    profile["bpm"] = (float(explicit_tempo_map[0]["bpm"]) if explicit_tempo_map
                                       else float(payload["bpm"]) if payload.get("bpm") not in {None, ""}
                                       else None)
                INTENSITY_ROOT.mkdir(parents=True, exist_ok=True)
                output = INTENSITY_ROOT / f"{task.task_id}_automatic.json"
                output.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")
                with task.lock:
                    if task.cancel_requested:
                        _finish_cancelled_unlocked(task)
                        return
                    task.result["intensity_profile"] = profile
                    effective_curve_source=("audio" if profile.get("model_prediction_available") is False else selected_source)
                    task.result["curve_source"] = effective_curve_source
                    task.result["requested_curve_source"] = source
                    task.result["intensity_profile_path"] = str(output)
                    task.status = "completed"
                    task.progress = 1.0
                    task.message = ("当前检查点未训练物量预览，已生成音频参考曲线" if profile.get("model_prediction_available") is False else
                        "模型负荷曲线已生成，可以拖动编辑" if effective_curve_source == "model" else "音频参考曲线已生成，可以拖动编辑")
                task.log(f"intensity_profile method={profile.get('method')} "
                         f"duration_sec={profile.get('duration_sec')} points={len(profile.get('points', []))}"
                         + ("；当前检查点未训练物量预览，显示音频参考" if profile.get('model_prediction_available') is False else ""))
                _close_task_log(task, status="completed", exit_code=0)
            except Exception as exc:  # task errors are visible to its separate poller
                with task.lock:
                    if task.cancel_requested:
                        _finish_cancelled_unlocked(task)
                        return
                    task.status = "failed"
                    task.error = str(exc)
                    task.message = "张力分析失败"
                    _close_task_log(task, status="failed", error=str(exc))

        threading.Thread(target=worker, name=f"intensity-{task.task_id}", daemon=True).start()
        self._json_response({"task_id": task.task_id})

    def _intensity_audio(self, task_id: str, *, send_body: bool = True) -> None:
        # Playback is limited to the audio explicitly selected for an analysis
        # task. This also supports external D: songs without opening arbitrary
        # filesystem downloads through the project-only download endpoint.
        task = _get_task(task_id)
        if task is None or task.kind not in ("intensity","composer_v2_curve","composer_v2_media"):
            return self._json_response({"error": "音频分析任务不存在"}, HTTPStatus.NOT_FOUND)
        path = Path(str(task.result.get("audio", "")))
        if not path.is_file():
            return self._json_response({"error": "分析音频已不存在"}, HTTPStatus.NOT_FOUND)
        size = path.stat().st_size
        start, end = 0, size - 1
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match or not any(match.groups()) or not size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if match.group(1):
                start = int(match.group(1))
                end = min(size - 1, int(match.group(2))) if match.group(2) else size - 1
            else:
                start = max(0, size - int(match.group(2)))
            if start >= size or end < start:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        length = max(0, end - start + 1)
        self.send_response(HTTPStatus.PARTIAL_CONTENT if range_header else HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if range_header:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if send_body:
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = length
                try:
                    while remaining:
                        block = handle.read(min(1024 * 1024, remaining))
                        if not block:
                            break
                        self.wfile.write(block)
                        remaining -= len(block)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass  # seeking in the player intentionally aborts old streams

    def do_HEAD(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path.startswith('/miaview/') or parsed.path=='/api/preview/resource':
            return self._chart_preview(parsed,head=True)
        if parsed.path == "/api/intensity/audio":
            return self._intensity_audio(parse_qs(parsed.query).get("id", [""])[0], send_body=False)
        if parsed.path == "/api/quality/audio":
            return self._quality_audio(parse_qs(parsed.query), send_body=False)
        self.send_response(HTTPStatus.NOT_FOUND)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _chart_preview(self, parsed, *, head=False):
        from maichart.webui import chart_preview, preview_assets
        root=WEBUI_ROOT/'preview_runtime'/'miaview'
        query=parse_qs(parsed.query)
        try:
            if parsed.path.startswith('/miaview/'):
                from urllib.parse import unquote
                path=preview_assets.asset_path(root,unquote(parsed.path[len('/miaview/'):]))
                return chart_preview.serve_file(self,path,head=head,immutable=True)
            if parsed.path=='/api/preview/status':
                return self._json_response(preview_assets.status(root))
            if parsed.path=='/api/preview/latest':
                return self._json_response({'preview':chart_preview.latest(project=PROJECT_ROOT,log_root=LOG_ROOT)})
            if parsed.path=='/api/preview/history':
                return self._json_response({'runs':chart_preview.history(project=PROJECT_ROOT,log_root=LOG_ROOT)})
            if parsed.path=='/api/preview/task':
                task_id=query.get('id',[''])[0]
                return self._json_response(chart_preview.describe(task_id,project=PROJECT_ROOT,log_root=LOG_ROOT,task=_get_task(task_id)))
            if parsed.path=='/api/preview/timeline':
                task_id=query.get('id',[''])[0]
                return self._json_response(chart_preview.describe_timeline(task_id,query.get('version',[''])[0],
                    project=PROJECT_ROOT,log_root=LOG_ROOT,task=_get_task(task_id)))
            if parsed.path=='/api/preview/hands':
                body=chart_preview.hand_phrase_view(query).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type','text/html; charset=utf-8')
                self.send_header('Cache-Control','no-store')
                self.send_header('Content-Length',str(len(body)))
                self.end_headers()
                if not head:self.wfile.write(body)
                return
            if parsed.path=='/api/preview/resource':
                path=chart_preview.resource_path(query.get('id',[''])[0])
                return chart_preview.serve_file(self,path,head=head,playback=True)
            return self._json_response({'error':'预览接口不存在'},404)
        except FileNotFoundError as exc:return self._json_response({'error':str(exc)},404)
        except (OSError,ValueError,KeyError,TypeError) as exc:return self._json_response({'error':str(exc)},400)

    def _start_generate(self, payload: dict[str, Any]) -> None:
        checkpoint = _required_path(payload.get("checkpoint"), "checkpoint", must_exist=True)
        checkpoint_payload = _load_checkpoint_payload(checkpoint)
        model_family = _checkpoint_model_family(checkpoint_payload)
        requested_family = payload.get("model_family")
        if requested_family not in (None, model_family) and (
            model_family in COMPOSER_V2_SCHEMAS
            or isinstance(requested_family, str) and requested_family in COMPOSER_V2_SCHEMAS
        ):
            raise ValueError(f"请求模型族与检查点不符，检查点属于 {model_family}")
        if model_family == 'chart_stream_v1':
            from maichart.webui.stream_api import start
            form_payload = dict(payload); form_payload['model_family'] = model_family
            return start(self, 'generate', form_payload, runtime=sys.modules[__name__])
        if model_family in {"song_form_v1", "song_form_v2"}:
            from maichart.webui.form_api import start_form_task
            form_payload = dict(payload)
            form_payload.setdefault("checkpoint", str(checkpoint))
            form_payload["model_family"] = model_family
            return start_form_task(self, "generate", form_payload, runtime=sys.modules[__name__])
        if model_family in COMPOSER_V2_SCHEMAS:
            from maichart.webui import composer_v2_api
            return composer_v2_api.start_generate(self, {**payload, "model_family": model_family, "checkpoint": str(checkpoint)}, runtime=sys.modules[__name__])
        if model_family == COMPOSER_MODEL_FAMILY:
            from maichart.webui import composer_api
            composer_payload = dict(payload)
            composer_payload["checkpoint"] = str(checkpoint)
            composer_payload["model_family"] = COMPOSER_MODEL_FAMILY
            return composer_api.start_generate(self, composer_payload, runtime=sys.modules[__name__])
        capabilities = checkpoint_capabilities(checkpoint_payload)
        if model_family == "unknown":
            raise ValueError(
                f"不支持的 checkpoint schema: {checkpoint_payload.get('schema')!r}。"
                f"只接受 {EVENT_CHECKPOINT_SCHEMA} 或已知旧固定帧 checkpoint。"
            )
        if capabilities["errors"]:
            raise ValueError("checkpoint capability contract invalid: " + "; ".join(capabilities["errors"]))
        explicit_tempo_map = (serialize_tempo_map(payload["tempo_map"])
                              if payload.get("tempo_map") is not None else None)
        tempo_map_hash = tempo_map_fingerprint(explicit_tempo_map)
        audio_features = payload.get("audio_features")
        audio = payload.get("audio")
        if audio_features and model_family == LEGACY_MODEL_FAMILY:
            audio_features_path = _required_path(audio_features, "audio features", must_exist=True)
        else:
            audio_features_path = None
        audio_path = _required_path(audio, "audio", must_exist=True) if audio else None
        if _is_event_family(model_family) and audio_path is None:
            raise ValueError("事件模型生成必须提供音频路径；它不读取旧版 audio_features 输入")
        if not _is_event_family(model_family) and audio_path is None and audio_features_path is None:
            raise ValueError("请导入音频或预计算的 audio_features.json")
        curve = None
        curve_condition_warnings = []
        if payload.get("intensity_curve_enabled", False):
            if not _is_event_family(model_family):
                raise ValueError("谱面张力曲线目前支持 event_v1 / event_ctx_v1")
            from maichart.generation.music_intensity import audio_sha256, validate_intensity_profile

            curve = validate_intensity_profile(payload.get("intensity_curve"))
            if curve.get("audio_sha256") != audio_sha256(audio_path):
                raise ValueError("张力曲线与当前音频不匹配：更换歌曲后请重新生成曲线")
            if curve.get("method") in {"learned_music_structure_v2", "learned_music_structure_v3"} and curve.get("checkpoint"):
                if curve.get("tempo_map_sha256") != tempo_map_hash:
                    raise ValueError("曲线预测使用的 tempo map 已变化，请用当前节拍设置重新生成曲线")
                curve_checkpoint = _resolve_path(curve["checkpoint"])
                if curve_checkpoint != checkpoint:
                    raise ValueError("曲线预测使用了另一个 checkpoint 路径，请重新生成曲线")
                from maichart.generation.event_cli import _file_identity
                identity = _file_identity(checkpoint)
                saved_identity = curve.get("checkpoint_identity")
                if not isinstance(saved_identity, dict):
                    raise ValueError("曲线缺少可验证的 checkpoint 身份信息，请重新生成曲线")
                saved_hash = saved_identity.get("sha256")
                same_size = saved_identity.get("size") == identity["size"]
                same_hash = isinstance(saved_hash, str) and saved_hash == identity["sha256"]
                old_browser_mtime_match = (
                    saved_hash is None and isinstance(saved_identity.get("mtime_ns"), (int, float))
                    and float(saved_identity["mtime_ns"]) == float(identity["mtime_ns"]))
                if not same_size or not (same_hash or old_browser_mtime_match):
                    raise ValueError("曲线预测所用 checkpoint 文件已被覆盖或身份不匹配，请用当前 checkpoint 重新生成曲线")
                from maichart.generation.event_cli import resolve_generation_condition
                current_condition, _ = resolve_generation_condition(
                    level=float(payload.get("level", GENERATION_DEFAULTS["level"])),
                    condition_data=payload.get("condition"),
                    condition_profile=_resolve_condition_profile(payload),
                    contract_params=(checkpoint_payload.get("data_contract", {}).get("condition_params") or {}),
                )
                if not isinstance(curve.get("condition"), dict):
                    raise ValueError("曲线缺少有效的 condition 条件快照，请重新生成曲线")
                context_differences = _learned_curve_timing_differences(curve, payload, tempo_map_hash)
                if context_differences:
                    detail = "；".join(context_differences[:12])
                    if len(context_differences) > 12:
                        detail += f"；另有 {len(context_differences) - 12} 项"
                    raise ValueError(
                        "曲线预测所用节拍设置已变化，请重新生成曲线后继续编辑"
                        f"（具体差异：{detail}）"
                    )
                condition_differences = _curve_condition_differences(curve["condition"], current_condition.to_dict())
                if condition_differences:
                    curve_condition_warnings = [
                        "曲线预测时的等级或风格与当前设置不同，将沿用原曲线并使用当前生成参数。"
                        "如需新的模型预测，可自行重新生成曲线。差异：" + "；".join(condition_differences)]
        tempo_mode = str(payload.get("tempo_mode", "constant")).strip().lower()
        intensity_mode = str(payload.get("intensity_mode", GENERATION_SAMPLING_DEFAULTS["intensity_mode"]))
        if _is_event_family(model_family):
            if tempo_mode not in {"auto", "constant"}:
                raise ValueError("事件模型的 tempo-mode 只能是 auto 或 constant")
            if intensity_mode not in {"auto", "model", "loudness", "multifeature"}:
                raise ValueError("强度跟随模式只能是 auto、model、multifeature 或 loudness")
        curve_strength = float(payload.get("intensity_curve_strength", 0.65))
        curve_mode = str(payload.get("intensity_curve_mode", "follow"))
        fine_note_strength = float(payload.get("fine_note_strength", 0.5))
        if not math.isfinite(fine_note_strength) or not 0.0 <= fine_note_strength <= 1.0:
            raise ValueError("细碎音符强度必须是 0–1 之间的有限值")
        local_onset_bias_strength = float(payload.get("local_onset_bias_strength", 0.0))
        if not math.isfinite(local_onset_bias_strength) or not 0.0 <= local_onset_bias_strength <= 1.0:
            raise ValueError("局部采音对齐指导强度必须是 0–1 之间的有限值")
        local_onset_guidance = (_is_event_family(model_family)
                                and bool(capabilities.get("local_onset_guidance", False)))
        if local_onset_bias_strength > 0 and not local_onset_guidance:
            raise ValueError(
                "当前 checkpoint 未训练可用的局部采音对齐辅助头；请检查 checkpoint 能力，"
                "并使用训练过 chart_onsets_v1 的 event checkpoint。"
            )
        conflict_enabled = bool(payload.get("conflict_detection_enabled", False))
        conflict_repair_mode = str(payload.get("conflict_repair_mode", "none"))
        conflict_retries = int(payload.get("conflict_retries", 0))
        conflict_kind_modes = payload.get("conflict_kind_modes")
        tap_on_slide_threshold_ms = float(payload.get("tap_on_slide_threshold_ms", 200.0))
        conflict_backtrack_windows = int(payload.get("conflict_backtrack_windows", 0))
        conflict_backtrack_budget = int(payload.get("conflict_backtrack_budget", 4))
        sustain_repair_mode = str(payload.get("sustain_repair_mode", "off"))
        note_repair_mode = str(payload.get("note_repair_mode", "delete")).strip().lower()
        if note_repair_mode not in {"delete", "edit", "edit_then_delete"}:
            raise ValueError("单 note 修复方式只能是 delete、edit 或 edit_then_delete")
        if conflict_repair_mode not in {"none", "local", "reject"}:
            raise ValueError("冲突处理方式只能是 none、local 或 reject")
        if not 0 <= conflict_retries <= 5:
            raise ValueError("冲突重试次数必须是 0–5")
        runtime_reference_mode = str(payload.get("runtime_reference_mode", "off")).strip().lower()
        if runtime_reference_mode not in {"off", "report", "reject"}:
            raise ValueError("运行时参考检查模式只能是 off、report 或 reject")
        # Old browser settings migrate to the embedded judge. Never execute a
        # persisted MiaCode.exe path, even if the previous UI supplied one.
        if runtime_reference_mode != "off" and not conflict_enabled:
            conflict_enabled = True
            conflict_repair_mode = "reject" if runtime_reference_mode == "reject" else "none"
        if conflict_enabled and not _is_event_family(model_family):
            raise ValueError("内嵌无理检测目前支持 event_v1/event_ctx_v1；旧固定帧模型请关闭此选项")
        if conflict_enabled and _is_event_family(model_family):
            from maichart.generation.miacode_native import ensure_available
            ensure_available()
        if not conflict_enabled and conflict_repair_mode != "none":
            raise ValueError("选择局部修复或拒绝生成时，请同时启用无理检测")
        if conflict_repair_mode == "none":
            conflict_retries = 0
        # Fine-grained note repair is meaningful only for local regeneration;
        # reject/detect-only keep the legacy delete policy for compatibility.
        effective_note_repair_mode = note_repair_mode if conflict_repair_mode == "local" else "delete"
        from maichart.generation.post_process import PostProcessConfig
        post_config_kwargs = dict(
            enable_conflict_detection=conflict_enabled,
            conflict_repair_mode=conflict_repair_mode,
            conflict_retries=conflict_retries,
            conflict_engine="miacode" if conflict_enabled else "static",
            conflict_kind_modes=conflict_kind_modes,
            tap_on_slide_threshold_ms=tap_on_slide_threshold_ms,
            conflict_backtrack_windows=conflict_backtrack_windows,
            conflict_backtrack_budget=conflict_backtrack_budget,
            sustain_repair_mode=sustain_repair_mode,
        )
        # Keep this bridge loadable while an older checkout is being upgraded;
        # the current PostProcessConfig includes this field and validates it.
        post_config_kwargs["note_repair_mode"] = effective_note_repair_mode
        PostProcessConfig(**post_config_kwargs)
        if not math.isfinite(curve_strength) or not 0.0 <= curve_strength <= 1.0:
            raise ValueError("曲线控制力度必须在 0–1 之间")
        if curve_mode not in {"follow", "hard", "soft", "strict"}:
            raise ValueError("曲线控制方式只能是 follow、hard、soft 或 strict")
        task = _create_task("generate")
        task.result["curve_condition_warnings"] = curve_condition_warnings
        task.result.update({"model_family": model_family, "checkpoint_schema": checkpoint_payload.get("schema")})
        seed, seed_randomized = _resolve_seed(payload)
        task.result.update({"seed": seed, "seed_randomized": seed_randomized})
        task.result.update({"conflict_engine": "miacode" if conflict_enabled else "disabled",
                            "runtime_reference_migrated": runtime_reference_mode != "off"})
        condition = payload.get("condition") or {"level": float(payload.get("level", GENERATION_DEFAULTS["level"]))}
        condition_path = CONDITION_ROOT / f"{task.task_id}.json"
        condition_path.write_text(json.dumps(condition, ensure_ascii=False, indent=2), encoding="utf-8")
        curve_path = None
        if curve is not None:
            INTENSITY_ROOT.mkdir(parents=True, exist_ok=True)
            curve_path = INTENSITY_ROOT / f"{task.task_id}_edited.json"
            stored_curve = {key: curve[key] for key in
                            ("schema", "audio_sha256", "duration_sec", "points", "method", "edited",
                             "checkpoint", "checkpoint_identity", "condition", "bpm", "bpm_input", "first", "tempo_mode",
                             "rest_regions", "tempo_changes", "explicit_tempo_map", "tempo_map_sha256")
                            if key in curve}
            curve_path.write_text(json.dumps(stored_curve, ensure_ascii=False), encoding="utf-8")
            task.result["intensity_curve_path"] = str(curve_path)
        requested_output = _resolve_path(payload.get("output") or GENERATED_ROOT / "maidata.txt")
        output_path = requested_output.parent / task.task_id / requested_output.name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        candidate_count = max(1, int(payload.get("candidates", 1)))
        output_ir = output_path.with_suffix(".chart.json")
        result_paths = _generation_result_paths(output_path, output_ir, candidate_count, model_family)
        if _is_event_family(model_family):
            args = [
                "-m", ("maichart.generation.event_ctx_cli" if model_family == EVENT_CTX_MODEL_FAMILY
                       else "maichart.generation.event_cli"),
                "--checkpoint", str(checkpoint),
                "--audio", str(audio_path),
                "--output", str(output_path),
                "--output-ir", str(output_ir),
                "--condition-file", str(condition_path),
                "--first", str(payload.get("first", 0.0)),
                "--guidance-scale", str(payload.get("guidance_scale", GENERATION_SAMPLING_DEFAULTS["guidance_scale"])),
                "--candidates", str(candidate_count),
                "--seed", str(seed),
                "--device", str(payload.get("device", "auto")),
                "--title", str(payload.get("title", "Generated maimai chart")),
                "--artist", str(payload.get("artist", "")),
                "--chart-level", str(payload.get("chart_level", "")),
                "--designer", str(payload.get("designer", "AI")),
                "--tempo-mode", tempo_mode,
                # Corpus-measured defaults (generation/conditions.py): the same
                # numbers the panel shows, so an API caller with a bare payload
                # gets a typical chart instead of a 0.5-style outlier.
                "--temperature", str(payload.get("temperature", GENERATION_SAMPLING_DEFAULTS["temperature"])),
                # Nucleus truncation keeps the frequent-token tail of the
                # distribution without the long-shot tokens; 0 disables it.
                "--top-p", str(payload.get("top_p", GENERATION_SAMPLING_DEFAULTS["top_p"])),
                # One CTRL-style pass over the newest N tokens: damps
                # note-level stutter without touching chorus-scale repeats.
                "--repetition-penalty", str(payload.get("repetition_penalty",
                                                        GENERATION_SAMPLING_DEFAULTS["repetition_penalty"])),
                "--repetition-window", str(payload.get("repetition_window",
                                                       GENERATION_SAMPLING_DEFAULTS["repetition_window"])),
                "--max-tokens", str(max(1, int(payload.get("max_tokens", GENERATION_SAMPLING_DEFAULTS["max_tokens"])))),
            ]
            if capabilities["fine_note_strength"]:
                args.extend(["--fine-note-strength", str(fine_note_strength)])
                task.result["fine_note_strength"] = fine_note_strength
            elif fine_note_strength != 0.5:
                warning = "当前 checkpoint 未训练 music_structure_v3 fine_rhythm；细碎音符控制已忽略。"
                task.result.setdefault("warnings", []).append(warning)
                print(f"warning: {warning}", flush=True)
            if local_onset_guidance:
                args.extend(["--local-onset-bias-strength", str(local_onset_bias_strength)])
                task.result["local_onset_bias_strength"] = local_onset_bias_strength
            if curve_path is not None:
                args.extend(["--intensity-curve", str(curve_path),
                             "--intensity-curve-strength", str(curve_strength),
                             "--intensity-curve-mode", curve_mode])
            if explicit_tempo_map is not None:
                tempo_path = CONDITION_ROOT / f"{task.task_id}_tempo.json"
                tempo_path.write_text(json.dumps(explicit_tempo_map, ensure_ascii=False, indent=2), encoding="utf-8")
                args.extend(["--tempo-map", str(tempo_path)])
            # Intensity following: the condition vector is song-level, so this is
            # what tells each window how loud the music actually is.  Passed
            # explicitly in both directions so the log always states the mode.
            if payload.get("intensity_follow", GENERATION_SAMPLING_DEFAULTS["intensity_follow"]):
                args.append("--intensity-follow")
            else:
                args.append("--no-intensity-follow")
            args.extend([
                "--intensity-follow-span",
                str(payload.get("intensity_follow_span",
                                GENERATION_SAMPLING_DEFAULTS["intensity_follow_span"])),
            ])
            args.extend(["--intensity-mode", intensity_mode])
            if payload.get("tail_damping", GENERATION_SAMPLING_DEFAULTS["tail_damping"]):
                args.append("--tail-damping")
            args.extend([
                "--tail-damping-windows",
                str(payload.get("tail_damping_windows",
                                GENERATION_SAMPLING_DEFAULTS["tail_damping_windows"])),
                "--tail-damping-strength",
                str(payload.get("tail_damping_strength",
                                GENERATION_SAMPLING_DEFAULTS["tail_damping_strength"])),
            ])
            # Audible-span trim: the clock is the file, so without this the silent
            # lead-in and the trailing silence are asked for notes (measured: 8
            # notes before the music started, 9 after it ended).
            if payload.get("audio_bounds_trim", GENERATION_SAMPLING_DEFAULTS["audio_bounds_trim"]):
                args.append("--audio-bounds-trim")
            else:
                args.append("--no-audio-bounds-trim")
            args.extend([
                "--audio-bounds-lead",
                str(payload.get("audio_bounds_lead", GENERATION_SAMPLING_DEFAULTS["audio_bounds_lead"])),
                "--silence-threshold",
                str(payload.get("silence_threshold", GENERATION_SAMPLING_DEFAULTS["silence_threshold"])),
                "--silence-window-share",
                str(payload.get("silence_window_share",
                                GENERATION_SAMPLING_DEFAULTS["silence_window_share"])),
            ])
            if payload.get("sample", GENERATION_SAMPLING_DEFAULTS["sample"]):
                args.append("--sample")
            # Embedded playability diagnostics are available to every event
            # checkpoint; the fine-rhythm control is gated by v3 capability.
            if conflict_enabled:
                args.extend(["--enable-conflict-detection", "--conflict-engine", "miacode"])
                if payload.get("detect_hard_conflicts", True):
                    args.append("--detect-hard-conflicts")
                else:
                    args.append("--no-detect-hard-conflicts")
                if payload.get("detect_soft_conflicts", False):
                    args.append("--detect-soft-conflicts")
                args.extend(["--conflict-repair-mode", conflict_repair_mode])
                if conflict_repair_mode != "none" and conflict_retries:
                    args.extend(["--conflict-retries", str(conflict_retries)])
                args.extend(["--conflict-kind-modes", json.dumps(conflict_kind_modes, ensure_ascii=False)
                             if conflict_kind_modes is not None else "null",
                             "--tap-on-slide-threshold-ms", str(tap_on_slide_threshold_ms),
                             "--conflict-backtrack-windows", str(conflict_backtrack_windows),
                             "--conflict-backtrack-budget", str(conflict_backtrack_budget),
                             "--sustain-repair-mode", sustain_repair_mode,
                             "--note-repair-mode", effective_note_repair_mode])
                task.result["conflict_detection_enabled"] = True
                task.result["conflict_repair_mode"] = conflict_repair_mode
                task.result["conflict_retries"] = conflict_retries if conflict_repair_mode != "none" else 0
                task.result["conflict_kind_modes"] = conflict_kind_modes
                task.result["tap_on_slide_threshold_ms"] = tap_on_slide_threshold_ms
                task.result["conflict_backtrack_windows"] = conflict_backtrack_windows
                task.result["conflict_backtrack_budget"] = conflict_backtrack_budget
                task.result["sustain_repair_mode"] = sustain_repair_mode
                task.result["note_repair_mode"] = effective_note_repair_mode
            if model_family == EVENT_CTX_MODEL_FAMILY:
                # The window layout is part of the data contract, so the
                # checkpoint is authoritative: the UI fields are only a copy, and
                # a stale or empty field used to put generation out of
                # distribution (the model then emitted a couple of notes per
                # window and stopped).  Mismatches are recorded, not obeyed.
                trained = (checkpoint_payload.get("data_contract", {}) or {}).get("family_params") or {}
                layout: dict[str, Any] = {}
                mismatches: list[str] = []
                for key, default in (("context_beats", 8), ("audio_margin_beats", 4),
                                     ("context_tokens", 192), ("overlap_beats", 0)):
                    provided = payload.get(key)
                    expected = trained.get(key)
                    value = int(expected) if expected is not None else int(provided if provided is not None else default)
                    layout[key] = value
                    if provided is not None and int(provided) != value:
                        mismatches.append(f"{key}: UI={int(provided)} 训练={value}")
                args.extend([
                    "--context-beats", str(layout["context_beats"]),
                    "--audio-margin-beats", str(layout["audio_margin_beats"]),
                    "--context-tokens", str(max(1, layout["context_tokens"])),
                    "--overlap-beats", str(max(0, layout["overlap_beats"])),
                ])
                task.result["context_layout"] = layout
                if mismatches:
                    task.result["context_layout_warnings"] = mismatches
                    print(f"generation_layout=from_checkpoint {'; '.join(mismatches)} "
                          f"(checkpoint values are used; retrain to change the layout)", flush=True)
            if payload.get("bpm") not in {None, ""}:
                args.extend(["--bpm", str(payload["bpm"])])
            # The corpus condition profile supplies the control values the model
            # was actually trained with.  Without it every control fell back to
            # 0.5, while the corpus medians sit 0.2-0.5 lower, and the decoder
            # held one arbitrary style for hundreds of beats.
            profile = _resolve_condition_profile(payload)
            if profile is not None:
                args.extend(["--condition-profile", str(profile)])
                task.result["condition_profile"] = str(profile)
            # A gold reference turns the quality report into an acceptance
            # verdict comparing this chart with the held-out gold charts.
            if payload.get("gold_stats_path"):
                gold_path = _required_path(payload["gold_stats_path"], "金标统计", must_exist=True)
                args.extend(["--gold-stats", str(gold_path)])
                task.result["gold_stats"] = str(gold_path)
        else:
            args = [
                "-m", "maichart.generation.cli",
                "--checkpoint", str(checkpoint),
                "--output", str(output_path),
                "--output-ir", str(output_ir),
                "--condition-file", str(condition_path),
                "--level", str(payload.get("level", GENERATION_DEFAULTS["level"])),
                "--first", str(payload.get("first", 0.0)),
                "--division", str(payload.get("division", GENERATION_SAMPLING_DEFAULTS["division"])),
                "--candidates", str(candidate_count),
                "--seed", str(seed),
                "--presence-threshold", str(payload.get("presence_threshold", 0.45)),
                "--button-threshold", str(payload.get("button_threshold", 0.45)),
                "--guidance-scale", str(payload.get("guidance_scale", 1.0)),
                "--device", str(payload.get("device", "auto")),
                "--title", str(payload.get("title", "Generated maimai chart")),
                "--artist", str(payload.get("artist", "")),
                "--chart-level", str(payload.get("chart_level", "")),
                "--designer", str(payload.get("designer", "AI")),
            ]
            if payload.get("bpm") not in {None, ""}:
                args.extend(["--bpm", str(payload["bpm"])])
            if explicit_tempo_map is not None:
                tempo_path = CONDITION_ROOT / f"{task.task_id}_tempo.json"
                tempo_path.write_text(json.dumps(explicit_tempo_map, ensure_ascii=False, indent=2), encoding="utf-8")
                args.extend(["--tempo-map", str(tempo_path)])
            if audio_features_path is not None:
                args.extend(["--audio-features", str(audio_features_path)])
            else:
                args.extend(["--audio", str(audio_path)])
        _run_subprocess_task(task, args, expected_epoch=None, result_paths=result_paths)
        self._json_response({"task_id": task.task_id, "curve_condition_warnings": curve_condition_warnings})

    def _gold_designers(self, payload: dict[str, Any]) -> None:
        """Designer histogram for the manifest, so gold criteria are discoverable."""

        manifest = _required_path(payload.get("manifest"), "训练 manifest", must_exist=True)
        data = json.loads(manifest.read_text(encoding="utf-8"))
        counter: Counter[str] = Counter()
        usable = 0
        for song in data.get("songs", []):
            for difficulty in song.get("difficulties", []):
                if not (difficulty.get("event_usable_for_training") or difficulty.get("usable_for_training")):
                    continue
                usable += 1
                name = str(difficulty.get("designer") or "").strip()
                counter[name or "<未填写>"] += 1
        self._json_response({
            "manifest": str(manifest),
            "usable_difficulties": usable,
            "designers": [{"name": name, "count": count} for name, count in counter.most_common(40)],
        })

    def _gold_scan(self, payload: dict[str, Any]) -> None:
        """Report what the gold folder holds, so the UI can preview it."""

        manifest = _required_path(payload.get("manifest"), "训练 manifest", must_exist=True)
        if not manifest.is_file():
            raise ValueError(f"训练 manifest 不存在：{manifest}")
        gold_root = payload.get("gold_root") or _default_gold_root(manifest, payload.get("raw_root"))
        gold_path = _resolve_path(gold_root)
        if not gold_path.is_dir():
            self._json_response({
                "gold_root": str(gold_path),
                "exists": False,
                "message": f"还没有 gold 文件夹：{gold_path}。请先创建它，并把每首金标曲放成独立文件夹"
                           f"（内含 maidata.txt 与 track.mp3/track.wav/track.ogg）。",
            })
            return
        from maichart.training.gold_set import scan_gold_folder

        report = scan_gold_folder(manifest, gold_root=gold_path)
        report["gold_root"] = str(gold_path)
        if not report.get("songs"):
            report["message"] = ("gold 文件夹里没有找到可用谱面：请确认每首歌是独立文件夹、"
                                 "里面有 maidata.txt 与 track.mp3/track.wav/track.ogg。")
        self._json_response(report)

    def _start_gold_build(self, payload: dict[str, Any]) -> None:
        """Split a manifest into pretrain / gold-finetune / gold-validation."""

        manifest = _required_path(payload.get("manifest"), "训练 manifest", must_exist=True)
        if not manifest.is_file():
            raise ValueError(f"训练 manifest 不存在：{manifest}")
        designers = [str(item).strip() for item in (payload.get("designers") or []) if str(item).strip()]
        song_ids = [str(item).strip() for item in (payload.get("song_ids") or []) if str(item).strip()]
        mode = str(payload.get("mode", "folder")).strip().lower()
        gold_root: Path | None = None
        if mode == "folder":
            gold_root = _resolve_path(
                payload.get("gold_root") or _default_gold_root(manifest, payload.get("raw_root"))
            )
            if not gold_root.is_dir():
                raise ValueError(
                    f"找不到 gold 文件夹：{gold_root}。请先把金标谱面按「每首一个文件夹」放进去"
                    f"（内含 maidata.txt 与 track.mp3/track.wav/track.ogg），或改用在训练集里按谱师名筛选。"
                )
        elif not designers and not song_ids:
            raise ValueError("请至少填写一位谱师名或一个 song_id：金标集必须来自明确的筛选条件")
        out_dir = _resolve_path(payload.get("out_dir") or _default_gold_out_dir(manifest))
        cache_dir = _resolve_path(payload.get("cache_dir") or str(WEBUI_ROOT / "cache"))
        # Writing the manifests into the folder that holds the gold charts is how
        # the outputs ended up mixed with the inputs and a second run nested one
        # level deeper ("gold/gold").  Refuse it here.
        if gold_root is not None and out_dir == gold_root:
            raise ValueError(
                f"输出目录不能与放谱面的 gold 文件夹相同：{out_dir}\n"
                "请把输出改到别处（例如训练集目录下的 gold_set），否则三份 manifest 会写进你的谱面文件夹。"
            )
        if gold_root is not None and gold_root in out_dir.parents:
            raise ValueError(
                f"输出目录不能位于 gold 谱面文件夹内部：{out_dir}\n"
                "否则重复执行会不断嵌套（gold/gold/…），并且清单里的相对路径会失效。"
            )
        val_ratio = float(payload.get("val_ratio", 0.3))
        if not 0.0 < val_ratio < 1.0:
            raise ValueError("验证集比例必须在 0 和 1 之间")
        task = _create_task("gold")
        pretrain = out_dir / "pretrain_manifest.json"
        finetune = out_dir / "gold_finetune_manifest.json"
        validation = out_dir / "gold_val_manifest.json"
        stats = out_dir / "gold_stats.json"
        task.result.update({
            "gold_dir": str(out_dir),
            "pretrain_manifest": str(pretrain),
            "gold_finetune_manifest": str(finetune),
            "gold_val_manifest": str(validation),
            "gold_stats": str(stats),
            "criteria": {"mode": mode, "gold_root": str(gold_root) if gold_root else None,
                         "designers": designers, "song_ids": song_ids,
                         "val_ratio": val_ratio, "min_note_count": int(payload.get("min_note_count", 0))},
        })
        args = [
            "-m", "maichart.training.gold_set", str(manifest),
            "--out-dir", str(out_dir), "--cache-dir", str(cache_dir),
            "--designers", ",".join(designers), "--song-ids", ",".join(song_ids),
            "--val-ratio", str(val_ratio), "--seed", str(int(payload.get("seed", 42))),
            "--min-note-count", str(max(0, int(payload.get("min_note_count", 0)))),
        ]
        if gold_root is not None:
            args.extend(["--gold-root", str(gold_root)])
        if payload.get("no_stats"):
            args.append("--no-stats")
        _run_subprocess_task(task, args, expected_epoch=None,
                             result_paths=[pretrain, finetune, validation, stats,
                                           out_dir / "gold_summary.json"])
        self._json_response({"task_id": task.task_id})

    def _start_acceptance(self, payload: dict[str, Any]) -> None:
        """Measure one chart and judge it against the gold reference."""

        maidata = _required_path(payload.get("maidata"), "谱面文件", must_exist=True)
        if not maidata.is_file():
            raise ValueError(f"谱面文件不存在：{maidata}")
        audio_value = payload.get("audio")
        audio = _required_path(audio_value, "音频", must_exist=True) if audio_value else None
        gold_value = payload.get("gold_stats")
        gold = _required_path(gold_value, "金标统计", must_exist=True) if gold_value else None
        cache_dir = _resolve_path(payload.get("cache_dir") or str(WEBUI_ROOT / "cache"))
        task = _create_task("acceptance")
        report = _resolve_path(payload.get("report") or str(GENERATED_ROOT / f"{task.task_id}_acceptance.json"))
        report.parent.mkdir(parents=True, exist_ok=True)
        task.result.update({
            "maidata": str(maidata), "audio": str(audio) if audio else None,
            "gold_stats": str(gold) if gold else None, "report": str(report),
        })
        args = [
            "-m", "maichart.generation.acceptance", str(maidata),
            "--difficulty", str(int(payload.get("difficulty", 5))),
            "--cache-dir", str(cache_dir), "-o", str(report),
            "--resolution", str(max(24, int(payload.get("resolution", 240)))),
        ]
        if audio is not None:
            args.extend(["--audio", str(audio)])
        if gold is not None:
            args.extend(["--gold-stats", str(gold)])
        if payload.get("bpm") not in {None, ""}:
            args.extend(["--bpm", str(payload["bpm"])])
        _run_subprocess_task(task, args, expected_epoch=None, result_paths=[report])
        self._json_response({"task_id": task.task_id})

    def _start_preprocess(self, payload: dict[str, Any]) -> None:
        model_family = _requested_model_family(payload)
        feature_profile = str(payload.get("feature_profile", "basic_v1"))
        if model_family == LEGACY_MODEL_FAMILY and feature_profile != "basic_v1":
            raise ValueError("当前可运行的音频特征方案是 basic_v1；rhythm_v2 还未接入预处理，请先使用 basic_v1。")
        raw_root = _required_path(payload.get("raw_root"), "raw dataset root", must_exist=True)
        cache_dir = _resolve_path(payload.get("cache_dir") or str(PROJECT_ROOT / "cache"))
        output = _resolve_path(payload.get("manifest") or str(raw_root / "training_manifest.json"))
        if output.is_file():
            existing = _read_training_manifest(output, raw_root)
            if existing.get("merged_from"):
                raise ValueError("联合训练清单不能作为预处理输出；请在‘当前预处理数据集’中选择一个原始数据集")
        existing_task = _find_preprocess_task(output)
        if existing_task is not None and existing_task.status in {"queued", "running", "cancelling"}:
            raise ValueError("这个训练集正在预处理，请等待当前任务完成，不需要再次点击预处理")
        task = _create_task("preprocess")
        # Keep the requested paths while the subprocess is running so the UI
        # can explain which manifest is being built before the file exists.
        task.result.update(
            {
                "raw_root": str(raw_root),
                "cache_dir": str(cache_dir),
                "manifest": str(output),
                "model_family": model_family,
            }
        )
        args = _preprocess_args(payload, raw_root=raw_root, cache_dir=cache_dir, output=output,
                                model_family=model_family)
        _run_subprocess_task(task, args, expected_epoch=None, result_paths=[output])
        self._json_response({"task_id": task.task_id})

    def _start_train(self, payload: dict[str, Any]) -> None:
        family = payload.get("model_family")
        if isinstance(family, str) and family in COMPOSER_V2_SCHEMAS:
            from maichart.webui import composer_v2_api
            return composer_v2_api.start_train(self, payload, runtime=sys.modules[__name__])
        if payload.get('model_family') == 'chart_stream_v1':
            from maichart.webui.stream_api import start
            form_payload=dict(payload)
            if payload.get('manifests') and hasattr(self, '_prepare_training_sources'):
                form_payload, selection = self._prepare_training_sources(form_payload)
                form_payload['dataset_selection'] = selection
            form_payload.setdefault('mode',payload.get('training_mode','fresh'))
            form_payload.setdefault('init_checkpoint',payload.get('training_checkpoint'))
            return start(self,'train',form_payload,runtime=sys.modules[__name__])
        if payload.get("model_family") in {"song_form_v1", "song_form_v2"}:
            from maichart.webui.form_api import start_form_task
            form_payload = dict(payload)
            form_payload.setdefault("init_checkpoint", payload.get("training_checkpoint"))
            form_payload.setdefault("mode", payload.get("training_mode", "fresh"))
            return start_form_task(self, "train", form_payload, runtime=sys.modules[__name__])
        if payload.get("model_family") == COMPOSER_MODEL_FAMILY:
            from maichart.webui import composer_api
            composer_payload, dataset_selection = _prepare_training_sources(payload)
            composer_payload.setdefault("mode", payload.get("training_mode", "fresh"))
            composer_payload.setdefault("init_checkpoint", payload.get("training_checkpoint"))
            if dataset_selection:
                composer_payload["dataset_selection"] = dataset_selection
            return composer_api.start_train(self, composer_payload, runtime=sys.modules[__name__])
        payload, dataset_selection = _prepare_training_sources(payload)
        model_family = _requested_model_family(payload)
        if model_family == LEGACY_MODEL_FAMILY and str(payload.get("feature_profile", "basic_v1")) != "basic_v1":
            raise ValueError("当前可运行的音频特征方案是 basic_v1；请先使用 basic_v1 训练。")
        manifest_value = payload.get("manifest")
        if not manifest_value:
            raise ValueError("请先填写训练 manifest 路径，并先完成训练集预处理")
        manifest = _resolve_path(str(manifest_value))
        auto_preprocess = bool(payload.get("auto_preprocess"))
        if auto_preprocess:
            # One click: build the manifest, then train, in a single task.  The
            # manifest legitimately does not exist yet, so nothing is validated
            # beyond the raw folder being present -- the output folder is created
            # here rather than making the user prepare it by hand.
            manifest.parent.mkdir(parents=True, exist_ok=True)
        elif not manifest.is_file():
            raise ValueError(
                f"训练 manifest 尚未生成: {manifest}。请先点击‘预处理训练集’，等待任务完成后再开始训练"
            )
        if manifest.is_file():
            pending = _manifest_pending_status(manifest)
            if pending is not None:
                raise ValueError(pending["message"])
        if manifest.is_file():
            data = _read_training_manifest(manifest, payload.get("raw_root"))
        else:
            data = {"songs": []}
        if auto_preprocess and data.get("merged_from"):
            raise ValueError("联合训练清单不能重新预处理；请分别预处理原始数据集，再使用‘开始训练’")
        if not _is_event_family(model_family) and not payload.get("include_unusable") and not any(
            difficulty.get("usable_for_training")
            for song in data.get("songs", [])
            for difficulty in song.get("difficulties", [])
        ):
            raise ValueError("当前训练集没有可训练难度。请点击‘检查训练集状态’，修复显示的过滤原因后重新预处理")
        quality_path = None
        preference_enabled = bool(payload.get("preference_enabled"))
        if bool(payload.get("quality_enabled")) or preference_enabled:
            if not _is_event_family(model_family):
                raise ValueError("质量加权和反面偏好训练目前只支持 event_v1 / event_ctx_v1")
            from maichart.training.quality_annotations import annotation_path, load_annotations

            quality_path = annotation_path(manifest)
            if payload.get("quality_annotations") and _resolve_path(str(payload["quality_annotations"])) != quality_path:
                raise ValueError("质量标注属于另一份训练集；请为当前 manifest 打开‘训练素材’并重新加载标注")
            annotations = load_annotations(quality_path)
            if not annotations["records"]:
                raise ValueError("当前训练集还没有已保存的质量标注；请先打开‘训练素材’标记谱面")
            if preference_enabled and not any(
                item.get("label") == "negative" and item.get("corrected_path")
                for item in annotations["records"]
            ):
                raise ValueError("偏好训练至少需要一个已上传修正版的反例；没有修正版的反例只会从正向学习中排除")
            preference_weight = float(payload.get("preference_weight", 0.05))
            preference_max_pairs = int(payload.get("preference_max_pairs", 32))
            if not math.isfinite(preference_weight) or not 0.0 <= preference_weight <= 1.0:
                raise ValueError("偏好训练强度必须是 0–1 的有限数字")
            if not 1 <= preference_max_pairs <= 512:
                raise ValueError("每轮反例窗口数必须在 1–512 之间")
        cache_dir = _resolve_path(payload.get("cache_dir") or str(PROJECT_ROOT / "cache"))
        checkpoint_dir = _resolve_path(payload.get("checkpoint_dir") or str(PROJECT_ROOT / "checkpoints" / model_family))
        planner_profile = str(payload.get("planner_profile", "auto"))
        teacher_mix = float(payload.get("plan_teacher_mix", 0.5))
        if planner_profile not in {"auto", "legacy_v1", "music_structure_v2",
                                   "music_structure_v3"}:
            raise ValueError("规划器模式只能是 auto、legacy_v1、music_structure_v2 或 music_structure_v3")
        if not math.isfinite(teacher_mix) or not 0.0 <= teacher_mix <= 1.0:
            raise ValueError("规划目标混合比例必须在 0–1 之间")
        validation_manifest = None
        if payload.get("validation_manifest"):
            if not _is_event_family(model_family):
                raise ValueError("旧固定帧基线不支持 validation-manifest；请选择事件模型，或清空验证路径")
            validation_manifest = _required_path(payload["validation_manifest"], "验证 manifest", must_exist=True)
            pending = _manifest_pending_status(validation_manifest)
            if pending is not None:
                raise ValueError(pending["message"])
            _read_training_manifest(validation_manifest)
            if validation_manifest == manifest:
                raise ValueError("训练和验证 manifest 不能是同一个文件；请先按歌曲划分数据集")
            assert_no_validation_overlap(manifest, validation_manifest)
        training_mode = str(payload.get("training_mode", "fresh")).strip().lower()
        if training_mode in {"from_scratch", "scratch", "new"}:
            training_mode = "fresh"
        if training_mode in {"continue", "checkpoint"}:
            training_mode = "resume"
        if training_mode in {"finetune", "fine_tune", "init"}:
            training_mode = "finetune"
        if training_mode not in {"fresh", "resume", "finetune"}:
            raise ValueError("训练方式只能是：fresh（从头）、resume（断点继续）或 finetune（已有模型加强训练）")
        condition_params = _event_condition_parameters(payload) if _is_event_family(model_family) else None
        try:
            learning_rate = float(payload.get("lr", 0.00002 if training_mode == "finetune" else 0.0002))
        except (TypeError, ValueError) as exc:
            raise ValueError("学习率必须是大于 0、且不超过 1 的有限数值") from exc
        if not math.isfinite(learning_rate) or not 0 < learning_rate <= 1:
            raise ValueError("学习率必须是大于 0、且不超过 1 的有限数值")
        if preference_enabled and training_mode == "fresh":
            raise ValueError("反面偏好训练需要已训练 checkpoint；先 fresh 做质量加权，再选择 finetune 启用修正版配对。")
        training_checkpoint = payload.get("training_checkpoint") or payload.get("checkpoint")
        training_start_epoch = 0
        inspection = None
        if training_mode != "fresh":
            if not training_checkpoint:
                raise ValueError("当前训练方式需要选择 checkpoint 文件或填写完整路径")
            training_checkpoint_path = _required_path(training_checkpoint, "训练 checkpoint", must_exist=True)
            inspection = _checkpoint_inspection(
                training_checkpoint_path, mode=training_mode, manifest=data, model_family=model_family,
            )
            if inspection["errors"]:
                raise ValueError("checkpoint 不兼容：\n- " + "\n- ".join(inspection["errors"]))
            if training_mode == "resume":
                training_start_epoch = max(0, int(inspection.get("epoch") or 0))
            if condition_params is not None:
                _check_event_condition_parameters(condition_params, inspection.get("data_contract", {}).get("condition_params"))
            stored_planner = inspection.get("model_config", {}).get("planner_profile", "legacy_v1")
            if planner_profile != "auto" and planner_profile != stored_planner:
                raise ValueError("改变音乐结构规划器需要 fresh 重新训练；原 checkpoint 可使用 auto 或其原规划器继续训练。")
        else:
            training_checkpoint_path = None
        onset_profile, onset_loss_weight, onset_weight_override = _resolve_onset_training_options(
            payload, model_family=model_family, training_mode=training_mode, inspection=inspection)
        input_policies = (resolve_input_policies(
            payload, checkpoint=inspection, mode=training_mode, onset_profile=onset_profile or "none")
            if _is_event_family(model_family) else None)
        action_state_profile = (resolve_action_state_profile(
            str(payload.get("action_state_profile", "auto")), checkpoint=inspection, mode=training_mode)
            if _is_event_family(model_family) else "none")
        if model_family in EVENT_FAMILIES and onset_profile == "chart_onsets_v1":
            stored_planner = ((inspection or {}).get("model_config") or {}).get("planner_profile")
            effective_planner = (stored_planner if planner_profile == "auto" and training_mode != "fresh"
                                 else MUSIC_STRUCTURE_V3_PROFILE if planner_profile == "auto"
                                 else planner_profile)
            if effective_planner != MUSIC_STRUCTURE_V3_PROFILE:
                raise ValueError("chart_onsets_v1 需要 music_structure_v3 planner；请将训练 profile 设为 v3 或使用兼容 checkpoint。")
        task = _create_task("train")
        if input_policies is not None:
            task.result["input_policies"] = input_policies
            task.result["action_state_profile"] = action_state_profile
            task.result["selection_metric"] = "validation_loss" if validation_manifest else "training_loss"
        if dataset_selection is not None:
            task.result["dataset_selection"] = dataset_selection
            task.result["manifest"] = str(manifest)
        epochs = max(1, int(payload.get("epochs", 20)))
        epoch_target = training_start_epoch + epochs
        seed, seed_randomized = _resolve_seed(payload)
        task.result.update({"seed": seed, "seed_randomized": seed_randomized,
                            "epoch_start": training_start_epoch,
                            "epochs_requested": epochs,
                            "epoch_target": epoch_target,
                            "epoch_semantics": ("additional_from_checkpoint" if training_mode == "resume"
                                                 else "stage_total")})
        if onset_profile is not None:
            task.result.update({"onset_profile": onset_profile, "onset_loss_weight": onset_loss_weight})
            if onset_weight_override:
                task.result.setdefault("warnings", []).append(
                    "resume 已使用 checkpoint 保存的 onset_loss_weight，忽略本次请求值。")
        if _is_event_family(model_family):
            try:
                cuda_memory_budget_gb = float(payload.get("cuda_memory_budget_gb", 0.0))
            except (TypeError, ValueError) as exc:
                raise ValueError("CUDA 显存预算必须是非负 GiB 数值；0 表示自动 60%。") from exc
            if not math.isfinite(cuda_memory_budget_gb) or cuda_memory_budget_gb < 0:
                raise ValueError("CUDA 显存预算必须是非负 GiB 数值；0 表示自动 60%。")
            task.result["cuda_memory_budget_gb"] = cuda_memory_budget_gb
            args = [
                # The cross-window family is the same trainer with a different
                # dataset and target_schema, so only the module name differs.
                "-m", ("maichart.training.train_event_ctx" if model_family == EVENT_CTX_MODEL_FAMILY
                       else "maichart.training.train_events"),
                "--manifest", str(manifest), "--cache-dir", str(cache_dir),
                "--checkpoint-dir", str(checkpoint_dir), "--epochs", str(epochs),
                "--lr", str(learning_rate),
                "--max-steps", str(max(0, int(payload.get("max_steps", 0)))),
                "--validation-max-steps", str(max(0, int(payload.get("validation_max_steps", 0)))),
                "--batch-size", str(max(1, int(payload.get("batch_size", 2)))),
                "--segment-beats", str(payload.get("segment_beats", 16)),
                "--d-model", str(int(payload.get("d_model", 256))),
                "--nhead", str(int(payload.get("nhead", 4))),
                "--num-layers", str(int(payload.get("num_layers", 4))),
                "--dim-feedforward", str(int(payload.get("dim_feedforward", 1024))),
                "--dropout", str(payload.get("dropout", 0.1)),
                "--condition-dropout", str(condition_params["dropout"]),
                "--plan-loss-weight", str(max(0.0, float(payload.get("plan_loss_weight", 0.1)))),
                "--planner-profile", planner_profile,
                "--plan-teacher-mix", str(teacher_mix),
                "--onset-profile", onset_profile,
                "--action-state-profile", action_state_profile,
                "--onset-loss-weight", str(onset_loss_weight),
                "--local-pooling-policy", input_policies["local_pooling_policy"],
                "--context-budget-policy", input_policies["context_budget_policy"],
                "--chart-filter-policy", input_policies["chart_filter_policy"],
                "--weight-decay", str(payload.get("weight_decay", 0.01)),
                # max_tokens is both the position grid and the padded length of
                # every batch, so it belongs to the training contract rather
                # than being a fixed 2048 the UI cannot reach.
                "--max-tokens", str(max(64, int(payload.get("max_tokens", 768)))),
                "--max-audio-tokens", str(max(128, int(payload.get("max_audio_tokens", 1024)))),
                 "--min-difficulty-index", str(max(1, min(6, int(payload.get("min_difficulty_index", 4))))),
                 "--max-difficulty-index", str(max(1, min(6, int(payload.get("max_difficulty_index", 6))))),
                 "--min-level", str(float(payload.get("min_level", 12.0))),
                 "--max-level", str(float(payload.get("max_level", 15.0))),
                 "--condition-default", str(condition_params["default"]),

                "--grad-accumulation", str(max(1, int(payload.get("grad_accumulation", 1)))),
                "--device", str(payload.get("device", "auto")),
                "--cuda-memory-budget-gb", str(cuda_memory_budget_gb),
                "--save-every", str(max(0, int(payload.get("save_every", 5)))),
                "--patience", str(max(0, int(payload.get("patience", 10)))),
                "--audio-cache-gb", str(float(payload.get("audio_cache_gb", 4.0))),
                "--prewarm-workers", str(payload.get("prewarm_workers", "auto")),
                "--seed", str(seed),
                "--condition-mask-prob", str(condition_params["mask_prob"]),
            ]
            if quality_path is not None:
                args.extend(["--quality-annotations", str(quality_path)])
            if preference_enabled:
                args.extend([
                    "--preference-enabled",
                    "--preference-weight", str(preference_weight),
                    "--preference-max-pairs", str(preference_max_pairs),
                ])
            if model_family == EVENT_CTX_MODEL_FAMILY:
                # Cross-window layout.  These are part of the contract, so they
                # are recorded in the checkpoint and compared on resume.
                args.extend([
                    "--context-beats", str(max(0, int(payload.get("context_beats", 8)))),
                    "--audio-margin-beats", str(max(0, int(payload.get("audio_margin_beats", 4)))),
                    "--context-tokens", str(max(1, int(payload.get("context_tokens", FRESH_CONTEXT_TOKENS)))),
                    "--overlap-beats", str(max(0, int(payload.get("overlap_beats", 0)))),
                    "--context-dropout",
                    str(min(1.0, max(0.0, float(payload.get("context_dropout", 0.15))))),
                    "--slide-oversample",
                    str(max(1, int(payload.get("slide_oversample", 2)))),
                    "--touch-oversample",
                    str(max(1, int(payload.get("touch_oversample", 1)))),
                    "--fine-rhythm-oversample",
                    str(max(1, int(payload.get("fine_rhythm_oversample", 1)))),
                    "--fine-rhythm-ratio-threshold",
                    str(min(1.0, max(0.0, float(payload.get("fine_rhythm_ratio_threshold", 0.25))))),
                ])
            if payload.get("no_amp"):
                args.append("--no-amp")
            if validation_manifest is not None:
                args.extend(["--validation-manifest", str(validation_manifest)])
            if training_mode == "resume":
                args.extend(["--resume", str(training_checkpoint_path)])
            elif training_mode == "finetune":
                args.extend(["--init-checkpoint", str(training_checkpoint_path)])
            result_paths = [checkpoint_dir / "event_last.pt", checkpoint_dir / "event_best.pt"]
            task.result.update({"model_family": model_family, "checkpoint_dir": str(checkpoint_dir)})
            self._dispatch_training(
                task, args, result_paths=result_paths, epochs=epochs, epoch_target=epoch_target,
                auto_preprocess=auto_preprocess,
                payload=payload, model_family=model_family, manifest=manifest, cache_dir=cache_dir,
            )
            return
        args = [
            "-m", "maichart.training.train_generator",
            "--manifest", str(manifest), "--cache-dir", str(cache_dir),
            "--checkpoint-dir", str(checkpoint_dir), "--epochs", str(epochs),
            "--batch-size", str(max(1, int(payload.get("batch_size", 2)))),
            "--segment-frames", str(max(1, int(payload.get("segment_frames", 512)))),
            "--max-len", str(max(1, int(payload.get("max_len", 4096)))),
            "--grad-accumulation", str(max(1, int(payload.get("grad_accumulation", 1)))),
            "--lr", str(learning_rate),
            "--weight-decay", str(payload.get("weight_decay", 0.01)),
            "--d-model", str(int(payload.get("d_model", 256))),
            "--nhead", str(int(payload.get("nhead", 4))),
            "--num-layers", str(int(payload.get("num_layers", 4))),
            "--dim-feedforward", str(int(payload.get("dim_feedforward", 1024))),
            "--dropout", str(payload.get("dropout", 0.1)),
            "--device", str(payload.get("device", "auto")),
            "--save-every", str(max(0, int(payload.get("save_every", 5)))),
            "--seed", str(seed),
            "--condition-dropout", str(payload.get("condition_dropout", 0.15)),
        ]
        if training_mode == "resume":
            args.extend(["--resume", str(training_checkpoint_path)])
        elif training_mode == "finetune":
            args.extend(["--init-checkpoint", str(training_checkpoint_path)])
        if payload.get("reset_optimizer"):
            args.append("--reset-optimizer")
        if payload.get("include_unusable"):
            args.append("--include-unusable")
        if payload.get("no_amp"):
            args.append("--no-amp")
        task.result.update({"model_family": model_family, "checkpoint_dir": str(checkpoint_dir)})
        self._dispatch_training(
            task, args, result_paths=[checkpoint_dir / "generator_last.pt"], epochs=epochs,
            epoch_target=epoch_target,
            auto_preprocess=auto_preprocess, payload=payload, model_family=model_family,
            manifest=manifest, cache_dir=cache_dir,
        )

    def _dispatch_training(self, task, args: list[str], *, result_paths: list[Path], epochs: int,
                           epoch_target: int,
                           auto_preprocess: bool, payload: dict[str, Any], model_family: str,
                           manifest: Path, cache_dir: Path) -> None:
        """Start training, optionally preceded by preprocessing in the same task.

        The one-click path writes both argument lists to a plan file and runs
        ``maichart.training.auto_pipeline``: preprocessing takes minutes and
        training hours, so chaining them inside the browser would leave the run
        orphaned by a page reload.
        """

        if auto_preprocess:
            raw_root = _required_path(payload.get("raw_root"), "raw dataset root", must_exist=True)
            prepare_argv = _preprocess_args(payload, raw_root=raw_root, cache_dir=cache_dir,
                                            output=manifest, model_family=model_family)
            # `_preprocess_args` returns subprocess-shaped argv (leading
            # `-m <module>`), but the wrapper calls the stage in-process, which
            # takes only the real arguments.  Passing the launcher prefix through
            # made argparse fail with "unrecognized arguments: -m <raw_root>"
            # before any preprocessing ran.  The trainer list below has always
            # stripped its own prefix (`args[2:]`); the prepare list simply
            # never got the same treatment.
            if _is_event_family(model_family):
                prepare_stage = prepare_argv[2:]
            else:
                # legacy launcher is `-m maichart.cli preprocess build ...`
                prepare_stage = prepare_argv[4:]
            plan = {
                "family": model_family,
                "prepare": prepare_stage,
                # args starts with "-m <module>"; the wrapper calls the trainer
                # directly, so only the real arguments are forwarded.
                "train": list(args[2:]),
            }
            plan_path = PLAN_ROOT / f"{task.task_id}_plan.json"
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
            task.result.update({
                "auto_preprocess": True,
                "raw_root": str(raw_root),
                "manifest": str(manifest),
                "plan": str(plan_path),
            })
            args = ["-m", "maichart.training.auto_pipeline", "--plan", str(plan_path)]
            # The manifest is produced by the first stage, so it is watched too.
            result_paths = [manifest, *result_paths]
        _run_subprocess_task(task, args, expected_epoch=epoch_target, result_paths=result_paths)
        self._json_response({"task_id": task.task_id})

    def _inspect_checkpoint(self, payload: dict[str, Any]) -> None:
        # Detect the imported file first. The main workbench may still hold a
        # stale event model-family selection while the user pastes a new
        # song_form checkpoint; route by schema so the UI can explain the
        # mismatch and offer the correct controls in place.
        requested_family = payload.get("model_family")
        if isinstance(requested_family, str) and requested_family in COMPOSER_V2_SCHEMAS:
            from maichart.webui import composer_v2_api
            return composer_v2_api.inspect(self, payload)
        checkpoint_value = payload.get("checkpoint_path") or payload.get("checkpoint")
        if checkpoint_value:
            candidate = _resolve_path(str(checkpoint_value))
            if candidate.is_file():
                try:
                    detected_payload = _load_checkpoint_payload(candidate)
                except (OSError, ValueError, RuntimeError, EOFError):
                    detected_payload = None
                if detected_payload is not None and _checkpoint_model_family(detected_payload) in COMPOSER_V2_SCHEMAS:
                    from maichart.webui.composer_v2_api import inspection
                    return self._json_response(inspection(candidate))
                if detected_payload is not None and _checkpoint_model_family(detected_payload) == 'chart_stream_v1':
                    from maichart.webui.stream_api import inspect_payload
                    result = inspect_payload(detected_payload)
                    result.update({'generation_entry':'/chart-stream'})
                    return self._json_response(result)
                if detected_payload is not None and _checkpoint_model_family(detected_payload) in {"song_form_v1", "song_form_v2"}:
                    from maichart.webui.form_api import inspect_form_checkpoint
                    result = inspect_form_checkpoint(candidate)
                    result.update({"model_family_label":"全曲事件模型 " + str(result.get("model_family")),
                                   "can_resume":bool(result.get("valid")),
                                   "can_init":bool(result.get("valid")),
                                   "data_contract":result.get("input_contract",{}),
                                   "generation_entry":"/"})
                    return self._json_response(result)
                if detected_payload is not None and _checkpoint_model_family(detected_payload) == COMPOSER_MODEL_FAMILY:
                    from maichart.composer.checkpoint import inspect_payload
                    result = inspect_payload(detected_payload)
                    result.update({"path": str(candidate), "model_family": COMPOSER_MODEL_FAMILY,
                                   "can_resume": bool(result.get("can_resume",result.get("valid"))),
                                   "can_init": bool(result.get("can_init")),
                                   "can_train": bool(result.get("can_train")),
                                   "can_generate": bool(result.get("valid")),
                                   "generation_entry": "/"})
                    return self._json_response(result)
        if payload.get('model_family') == 'chart_stream_v1':
            from maichart.webui.stream_api import start
            return start(self, 'inspect', payload, runtime=sys.modules[__name__])
        if payload.get("model_family") in {"song_form_v1", "song_form_v2"}:
            from maichart.webui.form_api import start_form_task
            form_payload = dict(payload)
            form_payload.setdefault("checkpoint", payload.get("checkpoint_path") or payload.get("checkpoint"))
            return start_form_task(self, "inspect", form_payload, runtime=sys.modules[__name__])
        if payload.get("model_family") == COMPOSER_MODEL_FAMILY:
            from maichart.webui import composer_api
            return composer_api.inspect(self, {
                "checkpoint": payload.get("checkpoint_path") or payload.get("checkpoint")
            })
        payload, dataset_selection = _prepare_training_sources(payload)
        checkpoint_path = _required_path(
            payload.get("checkpoint_path") or payload.get("checkpoint"),
            "checkpoint",
            must_exist=True,
        )
        manifest = None
        manifest_value = payload.get("manifest")
        if manifest_value:
            manifest_path = _resolve_path(str(manifest_value))
            if manifest_path.is_file():
                manifest = _read_training_manifest(manifest_path, payload.get("raw_root"))
        mode = str(payload.get("mode", "finetune")).strip().lower()
        if mode in {"continue", "checkpoint"}:
            mode = "resume"
        if mode in {"init", "fine_tune"}:
            mode = "finetune"
        if mode not in {"resume", "finetune", "generate"}:
            mode = "finetune"
        inspection = _checkpoint_inspection(
            checkpoint_path, mode=mode, manifest=manifest,
            model_family=None if mode == "generate" else _requested_model_family(payload),
        )
        if dataset_selection is not None:
            inspection["dataset_selection"] = dataset_selection
            inspection["manifest"] = payload["manifest"]
        self._json_response(inspection)

    def _inspect_manifest(self, payload: dict[str, Any]) -> None:
        source_preview = None
        if _requested_model_family(payload) in COMPOSER_V2_SCHEMAS and "training_source_preview" in payload:
            from .training_source_preview import inspect_training_sources

            try:
                payload, dataset_selection, data, source_preview = inspect_training_sources(payload, sys.modules[__name__])
            except (OSError, ValueError, RuntimeError) as exc:
                self._json_response({"ready": False, "message": str(exc)})
                return
        else:
            payload, dataset_selection = _prepare_training_sources(payload)
            data = None
        model_family = _requested_model_family(payload)
        manifest_value = payload.get("manifest")
        if not manifest_value:
            raise ValueError("请先填写训练 manifest 路径")
        manifest_path = _resolve_path(str(manifest_value))
        if data is None:
            pending = _manifest_pending_status(manifest_path)
            if pending is not None:
                self._json_response(pending)
                return
            data = _read_training_manifest(manifest_path, payload.get("raw_root"))
        songs = [song for song in data.get("songs", []) if isinstance(song, dict)]
        difficulty_records = [
            (song, difficulty)
            for song in songs
            for difficulty in song.get("difficulties", [])
            if isinstance(difficulty, dict)
        ]
        difficulties = [difficulty for _, difficulty in difficulty_records]
        is_event_manifest = (data.get("preprocessing") or {}).get("target_schema") == EVENT_MODEL_FAMILY
        use_event_qc = is_event_manifest and model_family != LEGACY_MODEL_FAMILY
        if _is_event_family(model_family) and is_event_manifest:
            event_feature_profile = (data.get("preprocessing") or {}).get("feature_profile")
            if event_feature_profile not in {None, "event_audio_v1", "event_audio_v2_rhythm"}:
                raise ValueError("事件模型 manifest 的 feature_profile 不受支持")
        reasons = Counter(
            str(reason)
            for difficulty in difficulties
            for reason in difficulty.get("filter_reasons", [])
        )
        audio_statuses = Counter(
            str((song.get("audio") or {}).get("status"))
            if (song.get("audio") or {}).get("status") is not None
            else "source_present" if song.get("audio_path") else "unknown"
            for song in songs
        )
        difficulty_details = [
            {
                "song_id": str(song.get("song_id") or "unknown"),
                "maidata_path": song.get("maidata_path"),
                "audio_path": song.get("audio_path"),
                "difficulty_index": difficulty.get("difficulty_index"),
                "level_raw": difficulty.get("level_raw"),
                "note_count": difficulty.get("note_count"),
                "usable_for_training": bool(difficulty.get("usable_for_training")),
                "event_usable_for_training": difficulty.get("event_usable_for_training"),
                "partial_parse": bool(difficulty.get("partial_parse")),
                "filter_reasons": list(difficulty.get("filter_reasons") or []),
                "parse_coverage": difficulty.get("parse_coverage"),
                "validation_issues": list(difficulty.get("validation_issues") or []),
                "unknown_token_samples": list(difficulty.get("unknown_token_samples") or []),
                "processing_error": difficulty.get("processing_error"),
            }
            for song in songs
            for difficulty in song.get("difficulties", [])
            if isinstance(difficulty, dict)
        ]
        self._json_response(
            {
                "manifest": str(manifest_path),
                "dataset_selection": dataset_selection,
                "schema": data.get("schema"),
                "ready": True,
                "state": "prepared",
                "source_root": _manifest_relative_path(data.get("source_root"), manifest_path),
                "cache_dir": _manifest_relative_path(data.get("cache_dir"), manifest_path),
                "song_count": len(songs),
                "difficulty_count": len(difficulties),
                "usable_difficulty_count": (
                    sum(1 for difficulty in difficulties if difficulty.get("usable_for_training"))
                    if not use_event_qc
                    else sum(1 for song, difficulty in difficulty_records if _event_difficulty_usable(song, difficulty))
                ),
                "filtered_difficulty_count": (
                    sum(1 for difficulty in difficulties if not difficulty.get("usable_for_training"))
                    if not use_event_qc
                    else sum(1 for song, difficulty in difficulty_records if not _event_difficulty_usable(song, difficulty))
                ),
                "model_family": model_family,
                "event_manifest": bool(is_event_manifest),
                "usable_count_basis": "event_manifest_qc" if use_event_qc else "frame_manifest_qc",
                "top_filter_reasons": reasons.most_common(8),
                "audio_statuses": dict(audio_statuses),
                "preprocessing": data.get("preprocessing") or {},
                "difficulty_details": difficulty_details[:100],
                "processing_errors": _manifest_processing_errors(data),
                "training_source_preview": source_preview,
            }
        )

    def _cancel_task(self, payload: dict[str, Any]) -> None:
        task = _get_task(str(payload.get("task_id", "")))
        if task is None:
            raise ValueError("任务不存在")
        _request_task_cancel(task)
        self._json_response(task.to_dict())

    def _upload(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            raise ValueError("上传文件为空或超过 20 GB 限制")
        boundary = _multipart_boundary(self.headers.get("Content-Type", ""))
        UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
        # The body is streamed part by part: file parts go to a temp file on
        # disk, so a multi-GB ZIP never sits in RAM.  Buffering the whole body
        # (the previous behaviour) made the browser drop the connection with
        # "Failed to fetch" on large training sets.
        with tempfile.TemporaryDirectory(dir=UPLOAD_ROOT, prefix="upload-") as tmp:
            fields = _parse_multipart_stream(self.rfile, boundary, length, Path(tmp))
            kind = str(fields.get("kind", "file"))
            file_info = fields.get("file")
            if not isinstance(file_info, tuple):
                raise ValueError("缺少 file 字段")
            filename, part_path = file_info
            safe_name = _safe_filename(filename)
            allowed = {
                "audio": {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma", ".mp4"},
                "audio_features": {".json"},
                "dataset_zip": {".zip"},
                "checkpoint": {".pt", ".pth"},
                "condition": {".json"},
                "levare_preferences": {".json", ".jsonl"},
                "maidata": {".txt", ".maidata"},
                'review_bundle': {'.zip'},
            }
            suffix = Path(safe_name).suffix.lower()
            if kind not in allowed or suffix not in allowed[kind]:
                raise ValueError(f"不支持的 {kind} 文件类型: {suffix}")
            stored = UPLOAD_ROOT / f"{uuid.uuid4().hex[:12]}_{safe_name}"
            shutil.move(str(part_path), stored)
        if kind == "dataset_zip":
            # Extraction runs in the background so the upload response returns
            # as soon as the bytes are on disk; the browser keeps the connection
            # open for minutes otherwise and large requests died mid-flight.
            upload_id = uuid.uuid4().hex[:8]
            final_root = DATASET_ROOT / Path(safe_name).stem / upload_id
            _start_extraction(stored, final_root, upload_id)
            return self._json_response(
                {
                    "kind": kind,
                    "path": str(final_root),
                    "name": safe_name,
                    "cache_dir": str(final_root / "cache"),
                    "manifest": str(final_root / "training_manifest.json"),
                    "upload_id": upload_id,
                    "extracting": True,
                }
            )
        response: dict[str, Any] = {"kind": kind, "path": str(stored), "name": safe_name}
        if kind == "audio":
            from maichart.composer_v2.audio_metadata import read_audio_metadata
            response["metadata"] = read_audio_metadata(stored)
        self._json_response(response)

    def _audio_metadata(self, payload: dict[str, Any]) -> None:
        raw_audio = payload.get("audio")
        if not isinstance(raw_audio, str) or not raw_audio.strip():
            raise ValueError("缺少 audio 路径")
        audio = _required_path(raw_audio.strip(), "audio", must_exist=True)
        if not audio.is_file():
            raise ValueError(f"audio 必须是文件: {audio}")
        from maichart.composer_v2.audio_metadata import read_audio_metadata
        self._json_response({"path": str(audio), "metadata": read_audio_metadata(audio)})

    def _download(self, raw_path: str) -> None:
        path = _resolve_path(raw_path)
        if not _is_relative_to(path, PROJECT_ROOT):
            return self._json_response({"error": "只允许下载项目目录中的文件"}, HTTPStatus.FORBIDDEN)
        if not path.is_file():
            return self._json_response({"error": "文件不存在"}, HTTPStatus.NOT_FOUND)
        size = path.stat().st_size
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(path.name)}")
        self.end_headers()
        with path.open('rb') as source:
            while chunk:=source.read(1024*1024):self.wfile.write(chunk)

    def _serve_static(self, name: str) -> None:
        path = (STATIC_ROOT / name).resolve()
        if not _is_relative_to(path, STATIC_ROOT) or not path.is_file():
            return self._json_response({"error": "静态文件不存在"}, HTTPStatus.NOT_FOUND)
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "text/plain")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 16 * 1024 * 1024:
            raise ValueError("请求体为空或过大")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return payload

    def _json_response(self, value: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        return


def _create_task(kind: str, *, checkpoint_dir: Path | None = None) -> TaskState:
    task = TaskState(task_id=uuid.uuid4().hex[:12], kind=kind)
    with TASKS_LOCK:
        if checkpoint_dir is not None:
            target = _canonical_checkpoint_dir(checkpoint_dir)
            for existing in TASKS.values():
                if (existing.kind in {"composer_train", "composer_v2_train"}
                        and existing.status in {"queued", "running", "cancelling"}
                        and existing.result.get("checkpoint_dir")
                        and _canonical_checkpoint_dir(existing.result["checkpoint_dir"]) == target):
                    raise ValueError("这个 checkpoint 目录已有 Composer 训练正在运行或取消，请等待任务退出")
            task.result["checkpoint_dir"] = str(checkpoint_dir)
        TASKS[task.task_id] = task
        for old_id, old_task in list(TASKS.items()):
            if old_id != task.task_id and old_task.status in {"completed", "failed", "cancelled"} and len(TASKS) > 20:
                del TASKS[old_id]
    return task


def _canonical_checkpoint_dir(path) -> str:
    value = Path(path).expanduser()
    if not value.is_absolute():
        value = PROJECT_ROOT / value
    return os.path.normcase(str(value.resolve()))


def _reserve_composer_training_task(checkpoint_dir: Path) -> TaskState:
    return _create_task("composer_train", checkpoint_dir=checkpoint_dir)


def _update_composer_progress(task: TaskState, line: str) -> None:
    """Translate Composer's JSON progress records into the common task shape."""

    prefix, separator, raw = line.partition(" ")
    if separator and prefix=='review_bundle':
        try:data=json.loads(raw)
        except (ValueError,TypeError):return
        task.result['review_bundle_progress']=data
        done,total=int(data.get('completed',0)),int(data.get('total',0))
        task.progress=min(.99,done/total) if total else 0.
        label=dict(collecting='整理已确认片段',packing='打包谱面与音频',verifying='核对片段包',importing='保存导入示范').get(data.get('stage'),'处理片段包')
        task.message=label+(f' {done}/{total}' if total else '')
        return
    if separator and prefix in ('candidate_scan','candidate_budget'):
        try:
            data = json.loads(raw)
            completed, total = int(data.get('completed', 0)), int(data.get('total', 0))
        except (ValueError, TypeError, AttributeError):
            return
        task.result[prefix] = data
        task.progress = min(.99, completed / total) if total else 0.
        if prefix=='candidate_budget':
            task.message = f'估算学习份额 {completed}/{total}' if total else '正在读取所选资料'
        else:
            stage = data.get('stage', 'scanning')
            name = dict(starting='启动检查',references='核对已有资料',identities='核对源谱与音频',
                        annotations='整理已有标注',scanning='检查谱面与音频',finalizing='汇总检查结果',complete='检查完成').get(stage, '检查候选谱面')
            task.message = name + (f' {completed}/{total}' if total else '')
            task.result['progress_indeterminate'] = not total
            if data.get('eta_sec') is not None:
                task.message += f'，本阶段预计剩余 {max(1, round(data["eta_sec"]/60))} 分钟'
        return
    if separator and prefix.startswith("composer_v2_"):
        try:
            data = json.loads(raw)
            if not isinstance(data, dict): return
        except ValueError:
            return
        task.result[prefix] = data
        stage = str(data.get("stage") or "")
        if "optimizer_steps" in data: task.result["optimizer_steps"] = data["optimizer_steps"]
        if prefix == "composer_v2_runtime":
            task.result["composer_v2_stage"] = stage
            task.result["progress_indeterminate"] = stage == "preparation"
            task.message = {"preparation": "准备谱面与音频特征", "training": "开始训练",
                            "failed": "任务失败"}.get(stage, "更新运行配置")
        elif prefix == "composer_v2_prepare":
            task.result["composer_v2_stage"] = "preparation"
            task.result["progress_indeterminate"] = True
            clock = task.result.get('_composer_v2_prepare_clock', {})
            now = time.monotonic()
            done, total = int(data.get('completed', 0)), int(data.get('total', 0))
            if clock.get('stage') != stage or done < clock.get('last', 0):
                clock = dict(stage=stage, started=now, initial=done)
            clock['last'] = done
            task.result['_composer_v2_prepare_clock'] = clock
            phase_elapsed = max(0., now-clock['started'])
            data.setdefault('elapsed_sec', phase_elapsed)
            if done-clock['initial'] >= 3 and phase_elapsed >= 3 and total > done:
                data['eta_sec'] = phase_elapsed*(total-done)/(done-clock['initial'])
            label = {"charts": "检查谱面源", "vocabulary": "建立词表与事件索引",
                     "audio": "准备音频特征"}.get(stage, "准备训练数据")
            task.message = f"{label} {data.get('completed', 0)}/{data.get('total', '?')}"
            if stage == 'audio' and 'cache_builds' in data:
                task.message += f"（复用 {data.get('cache_hits', 0)}，新建 {data['cache_builds']}）"
        elif prefix == 'composer_v2_position':
            task.result['composer_v2_stage'] = 'training'
            task.result['progress_indeterminate'] = False
            target = task.result.get('epoch_target')
            epoch, batch, total = data.get('epoch'), data.get('batch'), data.get('total')
            if target and epoch and total and batch is not None:
                task.progress = min(.99, max(0., (float(epoch)-1+min(1., float(batch)/float(total)))/float(target)))
            task.message = f'训练第 {epoch}/{target or "?"} 轮 · batch {batch}/{total}'
        elif prefix == "composer_v2_progress":
            task.result["composer_v2_stage"] = stage
            target = task.result.get("epoch_target")
            epoch = data.get("epoch")
            if stage == 'epoch_start':
                task.result['composer_v2_epoch_start'] = dict(data)
                task.result['progress_indeterminate'] = False
                task.message = f'训练第 {epoch}/{target or "?"} 轮 · 正在估算剩余时间'
            elif stage == 'validation':
                task.result['composer_v2_validation'] = dict(data)
                task.message = f'验证第 {epoch} 轮'
            elif stage == 'checkpoint_validation':
                task.result['composer_v2_checkpoint_validation'] = dict(data)
                history = task.result.setdefault('composer_v2_validation_history', [])
                history[:] = [row for row in history if row.get('optimizer_steps') != data.get('optimizer_steps')]
                history.append(dict(data))
                del history[:-200]
                task.message = f"第 {data.get('optimizer_steps', '?')} 步固定验证完成"
            elif stage == "training":
                data.setdefault("loss_scope", "run_quality_weighted_token_mean")
                task.result["composer_v2_training_metrics"] = dict(data)
                if data.get('slide_geometry_loss') is not None:
                    points = task.result.setdefault('composer_v2_slide_loss_history', [])
                    points.append({k: data.get(k) for k in ('optimizer_steps', 'slide_geometry_loss')})
                    del points[:-40]
                task.result["epoch"] = epoch
                task.result["progress_indeterminate"] = False
                batch, total = data.get("batch"), data.get("total")
                if target and epoch and total and batch is not None:
                    fraction = min(1., max(0., float(batch) / float(total)))
                    task.progress = min(.99, max(0., (float(epoch) - 1 + fraction) / float(target)))
                task.message = f"训练第 {epoch}/{target or '?'} 轮 · batch {batch}/{total}"
            elif stage == "epoch_complete":
                data.setdefault("loss_scope", "epoch_validation" if data.get("validation_loss") is not None else "epoch_training")
                task.result["composer_v2_epoch_metrics"] = dict(data)
                history = task.result.setdefault("composer_v2_epoch_history", [])
                history[:] = [row for row in history if row.get("epoch") != epoch]
                history.append(dict(data))
                del history[:-200]
                task.result["epoch"] = epoch
                if target and epoch is not None: task.progress = min(.99, float(epoch) / float(target))
                task.message = f"第 {epoch}/{target or '?'} 轮完成，验证与保存结果已更新"
            else:
                task.message = "跳过本次非有限数值更新" if stage == "nonfinite_update_skipped" else "更新训练状态"
        elif prefix == "composer_v2_checkpoint":
            task.result["composer_v2_stage"] = "checkpoint"
            # Checkpoint epoch is a completed-epoch cursor (zero during epoch 1),
            # not the one-based epoch in training progress records.
            task.message = f"保存检查点 · 参数更新 {data.get('optimizer_steps', 0)} 步"
        elif prefix == "composer_v2_batch":
            task.result['composer_v2_batch_progress'] = dict(data)
            task.progress = min(.99, max(0., float(data.get('progress',
                (data.get('completed', 0) + data.get('failed', 0)) / max(1, data.get('count', 1))))))
            task.result['progress_indeterminate']=False
            if data.get('status')=='preparing':task.message='批量生成 · 正在准备音频和模型'
            elif data.get('parallel',1)>1:
                task.message=f"批量并行 · 同时运行 {len(data.get('active',[]))}/{data['parallel']} 张 · 成功 {data.get('completed',0)}、失败 {data.get('failed',0)}"
            else:task.message = f"批量生成 · 第 {data.get('index', 1)}/{data.get('count', 1)} 张 · 已成功 {data.get('completed', 0)} 张"
        elif prefix == 'composer_v2_generation_progress':
            task.result['progress_indeterminate'] = not bool(data.get('audio_duration_sec'))
            task.progress = min(.99,max(0.,float(data.get('progress',0))))
            task.message = str(data.get('stage') or 'generating')
        elif prefix == "composer_v2_event":
            task.result["progress_indeterminate"] = True
            task.message = f"已生成 {data.get('events', 0)} 个事件 · 当前拍位 {data.get('beat', '?')}"
        elif prefix == "composer_v2_window":
            task.result["progress_indeterminate"] = True
            task.message = "生成窗口已完成，继续续写"
        elif prefix in {"composer_v2_rollback", "composer_v2_hold_release_repair"}:
            task.result["progress_indeterminate"] = True
            task.message = "正在回退并重试冲突位置" if prefix.endswith("rollback") else "正在修复 Hold 尾部冲突"
        elif prefix == 'composer_v2_auto_quality_progress':
            completed = int(data.get('completed', 0))
            total = int(data.get('total', 0))
            task.progress = completed / total if total else 0.
            task.result['progress_indeterminate'] = total <= 0
            task.message = f'自动质检 {completed}/{total} 张'
        elif prefix == 'composer_v2_auto_quality_audit':
            task.progress = 1.
            task.result['progress_indeterminate'] = False
            task.message = f"自动质检完成，已检查 {data.get('audited_charts', 0)} 张"
        elif prefix == "composer_v2_done":
            task.result["progress_indeterminate"] = False
            task.message = "谱面生成结束，正在收集输出"
        else:
            task.message = {"composer_v2_sampling": "生成采样设置已确定", "composer_v2_timing": "分析歌曲节拍"}.get(prefix, task.message)
        if prefix == 'composer_v2_timing' and all(isinstance(data.get(key),(int,float)) and math.isfinite(data[key]) for key in ('effective_bpm','effective_first')):
            task.message = f"节拍已确定：BPM {float(data['effective_bpm']):.4f}，起始偏移 {float(data['effective_first']):.5f} 秒"
        return
    if not separator or prefix not in {
        "form_prepare", "composer_prepare",
        "composer_runtime", "composer_stage", "composer_progress", "composer_epoch", "composer_checkpoint",
        "composer_recovery", "composer_validation", "composer_generation_validation",
    }:
        return
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return
    if not isinstance(data, dict):
        return
    if prefix in {'form_prepare','composer_prepare'}:
        task.result['composer_stage']='preparation'
        task.result['composer_preparation']=dict(data)
    elif prefix=='composer_runtime':
        task.result['composer_stage']='training'
        task.result['composer_runtime']=dict(data)
    elif prefix=='composer_stage':
        task.result['composer_training_stage']=dict(data)
    elif prefix=='composer_progress':
        task.result['composer_stage']='training'
        task.result['composer_metrics']=dict(data)
        history=task.result.setdefault('composer_metric_history',[])
        history.append(dict(data))
        del history[:-200]
    elif prefix=='composer_checkpoint':
        task.result['composer_stage']='checkpoint'
        task.result['composer_checkpoint']=dict(data)
    elif prefix=='composer_epoch':
        task.result['composer_stage']='epoch_complete'
    elif prefix=='composer_recovery':
        task.result['composer_recovery']=dict(data)
    elif prefix in {'composer_validation','composer_generation_validation'}:
        task.result[prefix]=dict(data)
    for key in (() if prefix in {'composer_validation','composer_generation_validation'} else
                ("epoch", "batch", "total", "optimizer_steps", "loss", "pointer_accuracy", "elapsed_sec", "path")):
        if key in data:
            task.result[key] = data[key]
    if prefix == "form_prepare":
        stage = str(data.get("stage") or "")
        if stage in {"preparing","preparation","chart"}:
            completed = int(data.get("completed_songs",data.get('completed')) or 0)
            total = int(data.get("total_songs",data.get('total')) or 0)
            task.message = f"Composer 准备歌曲 {completed}/{total}" if total else "Composer 准备音频与谱面"
        elif stage == "ready":
            charts = int(data.get("charts") or 0)
            task.message = f"Composer 已准备 {charts} 张谱面"
    elif prefix == "composer_prepare":
        stage = str(data.get("stage") or "")
        if stage == "scanning":
            completed = int(data.get("completed") or 0)
            total = int(data.get("total") or 0)
            samples = int(data.get("samples") or 0)
            task.message = f"Composer 扫描谱面 {completed}/{total} · {samples:,} 个事件"
        elif stage == "ready":
            samples = int(data.get("samples") or 0)
            task.result["samples"] = samples
            task.message = f"Composer 数据就绪 · {samples:,} 个事件"
        elif stage in {"audio_banks", "structure_banks", "audio_and_structure_banks"}:
            completed = int(data.get("completed_banks") or 0)
            total = int(data.get("total_banks") or 0)
            task.message = (f"Composer 预热音频与结构缓存 {completed}/{total}"
                            if total and data.get("status") != "ready"
                            else "Composer 音频与结构缓存就绪")
    elif prefix == "composer_runtime":
        if data.get("end_epoch") is not None:
            task.result["epoch_target"] = int(data["end_epoch"])
        if data.get("samples") is not None:
            task.result["samples"] = int(data["samples"])
        if data.get("parameters") is not None:
            task.result["parameters"] = int(data["parameters"])
    elif prefix == "composer_progress":
        total = int(data.get("total") or 0)
        batch = int(data.get("batch") or 0)
        epoch = int(data.get("epoch") or 0)
        epoch_target = int(task.result.get("epoch_target") or 0)
        batch_fraction = (batch / total) if total > 0 else 0.0
        first_epoch=int(task.result.get('composer_runtime',{}).get('start_epoch') or 1)
        run_epochs=max(1,epoch_target-first_epoch+1)
        task.progress = min(1.0, ((max(0, epoch-first_epoch)+batch_fraction)/run_epochs)
                           if epoch_target > 0 else batch_fraction)
        task.message = f"Composer epoch {epoch} · batch {batch}/{total}" if total else f"Composer epoch {epoch}"
    elif prefix == "composer_epoch":
        epoch = int(data.get("epoch") or 0)
        epoch_target = int(task.result.get("epoch_target") or 0)
        if epoch_target > 0:
            first_epoch=int(task.result.get('composer_runtime',{}).get('start_epoch') or 1)
            task.progress = min(1.0, (epoch-first_epoch+1)/max(1,epoch_target-first_epoch+1))
        task.message = f"Composer epoch {epoch} 完成"


def _finish_cancelled_unlocked(task: TaskState, *, exit_code=None) -> None:
    # Caller holds task.lock; workers mark terminal only after execution stops.
    task.status = "cancelled"
    task.cancel_pending = False
    task.cancel_error = None
    task.message = "任务已中断"
    _close_task_log(task, status="cancelled", exit_code=exit_code)


def _request_task_cancel(task: TaskState) -> None:
    with task.lock:
        if task.status in {"completed", "failed", "cancelled"} or task.cancel_pending:
            return
        task.cancel_requested = True
        task.status = "cancelling"
        task.message = "正在取消，等待当前阶段退出"
        process = task.process
        task.cancel_error = None
        task.cancel_pending = process is not None
        child_id = task.result.get('active_task_id') if task.kind == 'composer_v2_generation_queue' else None
    if child_id:
        child = _get_task(child_id)
        if child is not None:
            _request_task_cancel(child)
    if process is None:
        return
    try:
        if process.poll() is None:
            from maichart.webui.subprocess_control import terminate_task_process
            terminate_task_process(process)
    except Exception as exc:
        with task.lock:
            if task.status == "cancelling":
                task.cancel_error = str(exc)
                task.message = "取消失败，任务尚未确认停止；可重试取消"
    finally:
        with task.lock:
            task.cancel_pending = False


def _finish_if_cancelled(task: TaskState) -> bool:
    with task.lock:
        if task.cancel_requested:
            _finish_cancelled_unlocked(task)
            return True
    return False


def _run_subprocess_task(task: TaskState, args: list[str], *, expected_epoch: int | None, result_paths: list[Path],
                         on_finish=None, on_start=None) -> None:
    def worker() -> None:
        with task.lock:
            if task.cancel_requested:
                _finish_cancelled_unlocked(task)
                if on_finish is not None:
                    on_finish()
                return
            task.status = "running"
            task.message = "启动任务"
        env = os.environ.copy()
        if task.kind in ("composer_v2_evaluate", "composer_v2_candidate_audit", "composer_v2_auto_quality_audit",
                         "candidate_scan", "candidate_budget") or task.kind.startswith('review_bundle_'):
            env["CUDA_VISIBLE_DEVICES"] = ""
        if task.kind in ('candidate_scan','candidate_budget') or task.kind.startswith('review_bundle_'):
            env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        current_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(PROJECT_ROOT / "src") + (os.pathsep + current_pythonpath if current_pythonpath else "")
        # Windows OpenMP defaults to active spin-waiting: a GPU-bound training
        # loop measured ~6 cores of CPU time doing nothing, stealing issue slots
        # from the thread that feeds the GPU.  Passive waiting and a zero
        # blocktime remove the spin; both are user-overridable.
        env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        env.setdefault("KMP_BLOCKTIME", "0")
        # Windows PyTorch builds can reject expandable segments. Retained idle
        # blocks also count against WDDM residency; use supported native cache
        # collection there, keeping an explicit caller configuration intact.
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.7"
                       if os.name=="nt" else "expandable_segments:True")
        output_lock = ExitStack()
        try:
            if on_start is not None:
                on_start()
            _open_task_log(task, args)
            from maichart.webui import chart_preview
            generation = task.kind in chart_preview.GENERATION_KINDS
            prior = {}
            output_arg = chart_preview._argument(args, '--output') if generation else None
            if output_arg:
                from maichart.composer.training_lock import TrainingOutputBusyError, _directory_lock
                output = _resolve_path(output_arg)
                lock_key = uuid.uuid5(uuid.NAMESPACE_URL, os.path.normcase(str(output.with_suffix('')))).hex
                try:
                    output_lock.enter_context(_directory_lock(output.parent, f'.generation-{lock_key}.lock'))
                except TrainingOutputBusyError as exc:
                    raise ValueError('同一输出路径已有生成任务运行，请等待任务完成或选择另外的输出路径。') from exc
                prior = chart_preview.generation_stamps(result_paths)
            process = subprocess.Popen(
                [sys.executable, *args],
                cwd=PROJECT_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                bufsize=1,
                start_new_session=os.name != 'nt',
                creationflags=(subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' and (task.kind in ('candidate_scan','candidate_budget') or task.kind.startswith('review_bundle_')) else 0),
            )
            with task.lock:
                task.process = process
                cancel_after_launch = task.cancel_requested
            if cancel_after_launch and process.poll() is None:
                from maichart.webui.subprocess_control import terminate_task_process
                try:
                    terminate_task_process(process)
                except Exception as exc:
                    with task.lock:
                        task.cancel_error = str(exc)
                    task.log(f"取消进程失败，等待进程退出: {exc}")
            assert process.stdout is not None
            for line in process.stdout:
                task.log(line)
                if expected_epoch:
                    match = re.search(r"epoch=(\d+)", line)
                    if match:
                        task.progress = min(0.99, int(match.group(1)) / expected_epoch)
            code = process.wait()
            with task.lock:
                cancelled = task.cancel_requested
            if cancelled:
                with task.lock:
                    _finish_cancelled_unlocked(task, exit_code=code)
                return
            if code != 0:
                with task.lock:
                    if task.cancel_requested:
                        _finish_cancelled_unlocked(task, exit_code=code)
                        return
                    tail = "\n".join(task.logs[-6:])
                    task.error = f"子进程退出码 {code}" + (f"\n{tail}" if tail else "")
                    task.message = "任务失败"
                    _close_task_log(task, status="failed", exit_code=code, error=task.error)
                    task.status = "failed"
                return

            # Artifact visibility is part of task completion. Keep the task in
            # running state until all declared outputs have been collected.
            _collect_task_results(task, result_paths)
            if generation:
                record = dict(task_id=task.task_id, kind=task.kind, status='completed',
                              argv=task.argv, result=task.result, started=task.started_at,
                              ended=time.strftime('%Y-%m-%d %H:%M:%S'))
                try:
                    chart_preview.archive_generation(record, project=PROJECT_ROOT, log_root=LOG_ROOT, prior=prior)
                except (OSError, ValueError, TypeError) as exc:
                    message = f'本次生成的历史文件归档失败：{exc}'
                    task.result.update(generation_archive_error=message, download_urls=[])
                    task.log(message)
            missing = [str(path) for path in dict.fromkeys(result_paths) if not path.is_file()]
            if missing:
                task.result["missing_artifacts"] = missing
                task.log(f"artifact_warning missing={len(missing)} paths={'; '.join(missing)}")
            with task.lock:
                if task.cancel_requested:
                    _finish_cancelled_unlocked(task, exit_code=code)
                    return
                if generation and 'generation_archive' in task.result:
                    try:
                        chart_preview.save_history(record, log_root=LOG_ROOT, log_path=task.log_path)
                    except OSError as exc:
                        task.result['generation_history_error'] = str(exc)
                _close_task_log(task, status="completed", exit_code=0)
                task.status = "completed"
                task.progress = 1.0
                task.message = "任务完成" if not missing else "任务完成，但部分输出文件缺失"
        except Exception as exc:  # noqa: BLE001 - task state carries the error
            # A cancelled task remains live until its child really exits.
            process = task.process
            if task.cancel_requested and process is not None and process.poll() is None:
                process.wait()
            with task.lock:
                if task.cancel_requested:
                    _finish_cancelled_unlocked(task)
                    return
                task.status = "failed"
                task.error = str(exc)
                task.message = "任务启动失败"
                _close_task_log(task, status="failed", error=str(exc))
        finally:
            output_lock.close()
            with task.lock:
                task.process = None
            if on_finish is not None:
                on_finish()

    threading.Thread(target=worker, name=f"maichart-{task.kind}-{task.task_id}", daemon=True).start()


def _generation_result_paths(output: Path, output_ir: Path, count: int, model_family: str) -> list[Path]:
    paths: list[Path] = []
    for index in range(count):
        candidate = _candidate_path(output, index, count)
        paths.extend([candidate, _candidate_path(output_ir, index, count)])
        if _is_event_family(model_family):
            paths.extend([
                candidate.with_suffix(".quality.json"),
                candidate.with_name(candidate.stem + ".original.txt"),
                candidate.with_name(candidate.stem + ".original.chart.json"),
                candidate.with_name(candidate.stem + ".repaired.txt"),
            ])
    return paths


def _logs_root() -> Path:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    return LOG_ROOT


def _log_group_key(path: Path) -> str:
    """Both ``x.log`` and ``x.meta.json`` share this key, so pruning keeps them together."""

    return path.name.split(".")[0]


def _open_task_log(task: TaskState, argv: Sequence[str]) -> Path | None:
    """Start persisting a task's log; the file outlives the process and the UI."""

    task.argv = [str(value) for value in argv]
    task.started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        root = _logs_root()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = root / f"{stamp}_{task.kind}_{task.task_id}.log"
        handle = path.open("a", encoding="utf-8", buffering=1)
        handle.write(
            "# maichart task log (full stream; the UI keeps only the last 300 lines)\n"
            f"# task_id={task.task_id}\n# kind={task.kind}\n# started={task.started_at}\n"
            f"# cwd={PROJECT_ROOT}\n# argv={' '.join(task.argv)}\n"
        )
        task._handle = handle
        task.log_path = path
        task.result["log_path"] = str(path)
        return path
    except OSError as exc:  # a read-only or full disk must not break the task
        task.result["log_path_error"] = str(exc)
        return None


def _close_task_log(task: TaskState, *, status: str, exit_code: int | None = None,
                    error: str | None = None) -> None:
    """Finish the log file and write the sidecar the history list reads."""

    handle = task._handle
    ended = time.strftime("%Y-%m-%d %H:%M:%S")
    if handle is not None:
        try:
            handle.write(f"# finished={ended}\n# status={status}\n"
                         f"# exit_code={'' if exit_code is None else exit_code}\n")
            if error:
                first = str(error).splitlines()[0] if str(error).splitlines() else ""
                handle.write(f"# error={first}\n")
        except (OSError, ValueError):
            pass
        finally:
            try:
                handle.close()
            except (OSError, ValueError):
                pass
    task._handle = None
    task.ended_at = ended
    task.exit_code = exit_code
    path = task.log_path
    if path is None:
        return
    try:
        meta = {
            "task_id": task.task_id, "kind": task.kind, "status": status,
            "started": task.started_at, "ended": ended, "exit_code": exit_code,
            "argv": task.argv, "log": str(path),
            "log_bytes": path.stat().st_size if path.is_file() else 0,
            "error": (str(error) if error else "")[:2000],
        }
        if status == 'completed' and any(key in task.result for key in ('generation_archive','generation_archive_error')):
            keys = ('generation_archive','generation_archive_error','paths','files','download_urls')
            meta['result'] = {key:task.result[key] for key in keys if key in task.result}
        path.with_suffix(".meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        _prune_logs()
    except (OSError, ValueError) as exc:
        # Log persistence/retention cannot turn a stopped child into a live
        # task, or change a successful subprocess into a training failure.
        task.result["log_close_error"] = str(exc)


def _prune_logs(max_files: int | None = None, max_bytes: int | None = None) -> None:
    """Drop the oldest whole runs once the log directory exceeds its budget."""

    files_budget = LOG_KEEP_FILES if max_files is None else max_files
    bytes_budget = LOG_KEEP_BYTES if max_bytes is None else max_bytes
    if not LOG_ROOT.is_dir():
        return
    groups: dict[str, list[Path]] = {}
    for path in LOG_ROOT.iterdir():
        if path.is_file():
            groups.setdefault(_log_group_key(path), []).append(path)
    ordered = sorted(groups.items(),
                     key=lambda item: max(p.stat().st_mtime for p in item[1]))
    total = sum(p.stat().st_size for group in groups.values() for p in group)
    count = len(groups)
    for key, group in ordered:
        if count <= files_budget and total <= bytes_budget:
            break
        if count <= 1:
            break  # never delete the newest run
        for path in group:
            if not path.name.endswith('.meta.json'):
                continue
            try:
                meta = json.loads(path.read_text(encoding='utf-8'))
                if meta.get('status') == 'completed' and 'generation_archive' in (meta.get('result') or {}):
                    from maichart.webui.chart_preview import save_history
                    save_history(meta, log_root=LOG_ROOT, log_path=meta.get('log'))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        for path in group:
            try:
                total -= path.stat().st_size
                path.unlink()
            except OSError:
                pass
        count -= 1


def _persisted_logs(limit: int = 100) -> list[dict[str, Any]]:
    """List persisted runs, newest first, for the interface's history panel."""

    if not LOG_ROOT.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    meta_paths = sorted(LOG_ROOT.glob("*.meta.json"),
                        key=lambda path: path.stat().st_mtime, reverse=True)
    for meta_path in meta_paths[:limit]:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        log_path = Path(str(meta.get("log") or ""))
        exists = log_path.is_file()
        entries.append({
            "task_id": meta.get("task_id"), "kind": meta.get("kind"),
            "status": meta.get("status"), "started": meta.get("started"),
            "ended": meta.get("ended"), "exit_code": meta.get("exit_code"),
            "error": meta.get("error") or "",
            "log_path": str(log_path) if log_path else "",
            "bytes": log_path.stat().st_size if exists else 0,
            "download": (f"/api/download?path={quote(str(log_path))}"
                         if exists and _is_relative_to(log_path.resolve(), PROJECT_ROOT) else None),
        })
    return entries


def _collect_task_results(task: TaskState, result_paths: list[Path]) -> None:
    paths = list(result_paths)
    if task.kind.startswith('review_bundle_'):
        report=next((p for p in paths if p.is_file()),None)
        if report is not None:task.result['review_bundle']=json.loads(report.read_text(encoding='utf-8'))
    if task.kind=='candidate_budget':
        report_path=next((p for p in paths if p.is_file()),None)
        if report_path is not None:task.result['supervision']=json.loads(report_path.read_text(encoding='utf-8'))
    if task.kind in ('composer_v2_evaluate', 'composer_v2_candidate_audit'):
        report_path = next((path for path in paths if path.suffix.lower() == '.json' and path.is_file()), None)
        if report_path is not None:
            key = ('composer_v2_evaluation' if task.kind == 'composer_v2_evaluate'
                   else 'composer_v2_candidate_audit')
            task.result[key] = json.loads(report_path.read_text(encoding='utf-8-sig'))
            task.result['evaluation_scope'] = '离线诊断与参考一致度，不代表音乐质量或可玩性改善'
    if task.kind=='composer_v2_curve':
        curve_path=next((p for p in paths if p.is_file()),None)
        if curve_path is not None:task.result['intensity_profile']=json.loads(curve_path.read_text(encoding='utf-8'))
    if task.kind=='composer_v2_media':
        media_path=next((p for p in paths if p.is_file()),None)
        if media_path is not None:task.result['editor_media']=json.loads(media_path.read_text(encoding='utf-8'))
    if task.kind == 'composer_v2_generate':
        batch_path = next((p for p in paths if p.name.endswith('.composer_v2_batch.json') and p.is_file()), None)
        if batch_path is not None:
            try:
                batch = json.loads(batch_path.read_text(encoding='utf-8'))
                task.result['composer_v2_batch'] = batch
                for chart in batch.get('charts', []):
                    if chart.get('log'):paths.append(Path(chart['log']))
                    if chart.get('candidate_audit'):paths.append(Path(chart['candidate_audit']))
                    if chart.get('status') == 'completed':
                        paths.extend(Path(chart[key]) for key in ('output', 'package_chart', 'package_audio', 'report') if chart.get(key))
                    elif chart.get('diagnostic'):
                        paths.append(Path(chart['diagnostic']))
            except (OSError, ValueError, TypeError) as exc:
                task.result['composer_v2_batch_error'] = str(exc)
    if task.kind == "train" and _is_event_family(task.result.get("model_family")):
        paths.extend(sorted(Path(task.result["checkpoint_dir"]).glob("event_epoch_[0-9][0-9][0-9].pt")))
    existing = list(dict.fromkeys(path for path in paths if path.is_file()))
    task.result["paths"] = [str(path) for path in existing]
    task.result["files"] = [path.name for path in existing]
    task.result["download_urls"] = [
        f"/api/download?path={quote(str(path))}" if _is_relative_to(path.resolve(), PROJECT_ROOT) else None
        for path in existing
    ]
    if task.kind == 'chart_stream_generate':
        report_path = next((path for path in existing if path.name.endswith('.stream.json')), None)
        if report_path is not None:
            try:
                report = json.loads(report_path.read_text(encoding='utf-8-sig'))
                task.result.update(stream_report=report,
                    generation_status=report.get('generation_status'),
                    timing_diagnostics=report.get('timing_diagnostics', {}))
            except (OSError, ValueError) as exc:
                task.result['stream_report_error'] = str(exc)
        return
    if task.kind == 'composer_v2_generate':
        batch = task.result.get('composer_v2_batch', {})
        labels = {}
        for chart in batch.get('charts', []):
            for key in ('output', 'package_chart', 'package_audio', 'report', 'diagnostic'):
                if chart.get(key):
                    path = Path(chart[key])
                    labels[path] = f"第{chart['index']}张 · seed {chart['seed']} · {path.name}"
        if labels:
            task.result['files'] = [labels.get(path, path.name) for path in existing]
        report_path = next((path for path in existing if path.name.endswith('.composer_v2.json')), None)
        if report_path is not None:
            try:
                task.result['composer_v2_report'] = json.loads(report_path.read_text(encoding='utf-8-sig'))
            except (OSError, ValueError) as exc:
                task.result['composer_v2_report_error'] = str(exc)
        return
    if task.kind == 'composer_generate':
        report_path=next((path for path in existing if path.name.endswith('.composer.json')),None)
        if report_path is not None:
            try:
                task.result['composer_report']=json.loads(report_path.read_text(encoding='utf-8-sig'))
            except (OSError,ValueError) as exc:
                task.result['composer_report_error']=str(exc)
        return
    if task.kind == "acceptance":
        # Hand the report straight to the interface; the panel draws it.
        report_path = Path(str(task.result.get("report", "")))
        if report_path.is_file():
            try:
                task.result["acceptance_report"] = json.loads(report_path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as exc:
                task.result["acceptance_error"] = f"无法读取验收报告: {exc}"
        else:
            task.result["acceptance_error"] = "验收任务没有写出报告文件"
        return
    if task.kind == "gold":
        summary_path = Path(str(task.result.get("gold_dir", ""))) / "gold_summary.json"
        if summary_path.is_file():
            try:
                task.result["gold_summary"] = json.loads(summary_path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as exc:
                task.result["gold_error"] = f"无法读取金标汇总: {exc}"
        for key in ("pretrain_manifest", "gold_finetune_manifest", "gold_val_manifest", "gold_stats"):
            value = task.result.get(key)
            if value and Path(str(value)).is_file():
                task.result[f"{key}_exists"] = True
        return
    if task.kind != "generate":
        return
    quality_paths = [path for path in paths if path.name.endswith(".quality.json")]
    task.result["quality_report_expected"] = bool(quality_paths)
    task.result["quality_report_exists"] = any(path.is_file() for path in quality_paths)
    reports = []
    for path in quality_paths:
        report: dict[str, Any] = {"path": str(path), "exists": path.is_file()}
        if path.is_file():
            try:
                report["diagnostics"] = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as exc:
                report["error"] = f"无法读取质量诊断: {exc}"
        reports.append(report)
    task.result["quality_reports"] = reports
    task.result["quality_notice"] = "语法通过不代表可玩、难度达标或音乐贴合；请检查诊断并人工试玩。"


def _all_tasks() -> list[TaskState]:
    with TASKS_LOCK:
        return list(TASKS.values())


def _get_task(task_id: str) -> TaskState | None:
    with TASKS_LOCK:
        return TASKS.get(task_id)


def _find_preprocess_task(manifest_path: Path) -> TaskState | None:
    """Return the newest preprocess task that targets ``manifest_path``."""

    target = manifest_path.resolve()
    with TASKS_LOCK:
        candidates = [
            task
            for task in TASKS.values()
            if task.kind == "preprocess"
            and task.result.get("manifest")
            and Path(str(task.result["manifest"])).resolve() == target
        ]
    return candidates[-1] if candidates else None


def _manifest_pending_status(manifest_path: Path) -> dict[str, Any] | None:
    task = _find_preprocess_task(manifest_path)
    if task is not None and task.status in {"queued", "running", "cancelling"}:
        state = "processing"
        message = "正在预处理这个训练集；请等待右侧任务完成。预处理完成后才能检查和训练。"
    elif task is not None and task.status in {"failed", "cancelled"}:
        state = "preprocess_failed"
        message = "这个训练集的预处理失败或已中断，请查看任务日志，修复后重新点击‘预处理训练集’。"
    elif not manifest_path.is_file():
        state = "not_preprocessed"
        message = "尚未生成训练清单（training_manifest.json）。上传 ZIP 只会解压文件；请先点击‘预处理训练集’，完成后会自动检查。"
    else:
        return None
    return {
        "ready": False,
        "state": state,
        "manifest": str(manifest_path),
        "message": message,
        "task_id": task.task_id if task is not None else None,
    }


def _manifest_relative_path(value: Any, manifest_path: Path) -> str | None:
    if not value:
        return None
    path = Path(str(value))
    if not path.is_absolute():
        path = manifest_path.parent / path
    return str(path.resolve())


def _read_training_manifest(manifest_path: Path, raw_root: Any = None) -> dict[str, Any]:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"训练清单不是有效 JSON，请重新预处理: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != "maichart-training-manifest-v1":
        raise ValueError("这不是训练清单，请先点击‘预处理训练集’")
    source = _manifest_relative_path(data.get("source_root"), manifest_path)
    if raw_root and source and _resolve_path(str(raw_root)) != Path(source):
        raise ValueError(
            f"当前训练清单属于另一份原始训练集（数据源: {source}）。请重新选择对应的已上传训练集，或点击‘预处理训练集’为当前目录生成新清单"
        )
    return data


def _dataset_api() -> DatasetAPI:
    # Resolve roots at call time, including isolated test/QA workspaces.
    return DatasetAPI(project_root=PROJECT_ROOT, dataset_root=DATASET_ROOT, workspace_root=WEBUI_ROOT)


def _prepare_training_sources(payload: dict[str, Any], *, preview_root: Path | None = None,
                              preview_audio_digest=None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Use the same selected sources for inspection and actual training."""
    manifests = payload.get("manifests")
    auto_quality_manifests = payload.get("auto_quality_manifests")
    prepare_options = {}
    roles = payload.get("mechanics_manifests")
    if roles:
        if not isinstance(roles, list) or any(not isinstance(p, str) or not p.strip() for p in roles):
            raise ValueError("仅练动作的来源必须是训练清单路径列表")
        if not manifests or payload.get("auto_preprocess"):
            raise ValueError("请先勾选本次联合训练的来源")
        prepare_options["mechanics_manifests"] = [str(_resolve_path(p)) for p in roles]
    if auto_quality_manifests is not None:
        if _requested_model_family(payload) not in COMPOSER_V2_SCHEMAS:
            raise ValueError("按来源采用自动体检仅适用于 Composer v2")
        if (not isinstance(auto_quality_manifests, list)
                or any(not isinstance(value, str) or not value.strip() for value in auto_quality_manifests)):
            raise ValueError("采用正式体检的来源必须是训练清单路径列表")
        if not manifests or payload.get("auto_preprocess"):
            raise ValueError("请先从已预处理的训练数据集中选择采用正式体检的来源")
        prepare_options["auto_quality_manifests"] = list(dict.fromkeys(
            str(_resolve_path(value)) for value in auto_quality_manifests))
    if manifests is None or manifests == []:
        return payload, None
    if not isinstance(manifests, list) or any(not isinstance(value, str) or not value.strip() for value in manifests):
        raise ValueError("训练数据集列表必须是非空路径组成的列表")
    manifests = list(dict.fromkeys(str(_resolve_path(value)) for value in manifests))
    if payload.get("auto_preprocess") and len(manifests) > 1:
        raise ValueError("联合训练前请分别预处理选中的数据集，然后点击‘开始训练’；一键预处理只处理当前单个数据集。")
    if payload.get("auto_preprocess") and len(manifests) == 1:
        if _resolve_path(str(payload.get("manifest") or "")) != Path(manifests[0]):
            raise ValueError("一键预处理的当前目录与勾选的数据集不一致，请先切换到这份数据集。")
        return payload, None
    for value in manifests:
        pending = _manifest_pending_status(Path(value))
        if pending is not None:
            raise ValueError(pending["message"] + f" 数据集：{Path(value).parent.name}")
    family = _requested_model_family(payload)
    if preview_root is None:
        prepared = _dataset_api().prepare(manifests, model_family=family, **prepare_options)
    else:
        prepared = _dataset_api().prepare(manifests, model_family=family, preview_root=preview_root,
                                          preview_audio_digest=preview_audio_digest, **prepare_options)
    preserved_cache_dir = (
        payload.get("cache_dir")
        if family in ({COMPOSER_MODEL_FAMILY} | COMPOSER_V2_SCHEMAS.keys()) and str(payload.get("cache_dir") or "").strip()
        else None
    )
    result = dict(payload)
    result.update({"manifest": prepared["manifest"], "raw_root": prepared.get("raw_root") or "",
                   "cache_dir": preserved_cache_dir or prepared["cache_dir"], "auto_preprocess": False})
    if result.get("quality_enabled") or result.get("preference_enabled"):
        result["quality_annotations"] = prepared.get("quality_annotations") or prepared.get("annotation_path")
    return result, prepared


def _event_difficulty_usable(song: dict[str, Any], difficulty: dict[str, Any]) -> bool:
    """Use event-preprocessor QC fields without trusting fixed-frame flags."""

    if difficulty.get("event_usable_for_training") is not None:
        return bool(difficulty.get("event_usable_for_training"))
    if difficulty.get("event_qc"):
        return not bool((difficulty.get("event_qc") or {}).get("errors"))
    # New event manifests may intentionally keep the shared field false for
    # fixed-frame compatibility; source paths and the explicit event marker are
    # the gate until the new CLI adds richer QC fields.
    return bool(
        song.get("maidata_path") and song.get("audio_path")
    ) or bool(difficulty.get("maidata_path") or difficulty.get("source_path"))


def _event_condition_parameters(payload: dict[str, Any]) -> dict[str, Any]:
    controls = {"mask_prob": ("condition_mask_prob", "条件随机遮罩", 0.5),
                "dropout": ("condition_dropout", "条件随机丢弃（CFG 锚）", 0.0),
                "default": ("condition_default", "被遮罩控制默认值", 0.5)}
    values: dict[str, Any] = {"null_embedding": True, "null_policy": "masked_condition_controls"}
    for key, (field, label, fallback) in controls.items():
        try:
            value = float(payload.get(field, fallback))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}（{field}）必须是 0–1 的有限数字") from exc
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{label}（{field}）必须是 0–1 的有限数字")
        values[key] = value
    return values


def _resolve_onset_training_options(
    payload: dict[str, Any], *, model_family: str, training_mode: str,
    inspection: dict[str, Any] | None,
) -> tuple[str | None, float | None, bool]:
    has_options = "onset_profile" in payload or "onset_loss_weight" in payload
    if not _is_event_family(model_family):
        if has_options:
            raise ValueError("局部采音对齐训练选项只支持 event_v1 / event_ctx_v1")
        return None, None, False

    profile = str(payload.get("onset_profile", "auto")).strip().lower()
    if profile not in ONSET_PROFILES:
        raise ValueError("onset_profile 只能是 auto、none 或 chart_onsets_v1")
    try:
        requested_weight = float(payload.get("onset_loss_weight", 0.2))
    except (TypeError, ValueError) as exc:
        raise ValueError("onset_loss_weight 必须是非负有限数值") from exc
    if not math.isfinite(requested_weight) or requested_weight < 0:
        raise ValueError("onset_loss_weight 必须是非负有限数值")

    weight_overridden = False
    if training_mode == "resume":
        inspection = inspection or {}
        contract = inspection.get("data_contract") or {}
        stored_params = contract.get("onset_params") or {}
        model_config = inspection.get("model_config") or {}
        training = inspection.get("onset_training") or {}
        stored_profile = (stored_params.get("profile") or model_config.get("onset_profile") or "none")
        if stored_profile not in {"none", "chart_onsets_v1"}:
            raise ValueError(f"checkpoint 保存了不支持的 onset_profile：{stored_profile!r}")
        stored_weight = stored_params.get("loss_weight", training.get("loss_weight", 0.2))
        try:
            stored_weight = float(stored_weight)
        except (TypeError, ValueError) as exc:
            raise ValueError("checkpoint 的 onset_loss_weight 无效，不能 resume") from exc
        if not math.isfinite(stored_weight) or stored_weight < 0:
            raise ValueError("checkpoint 的 onset_loss_weight 无效，不能 resume")
        if profile != "auto" and profile != stored_profile:
            raise ValueError(
                "resume 不能改变 checkpoint 的 onset_profile；要启用或关闭 onset head，请使用 finetune。"
            )
        profile = stored_profile
        weight_overridden = not math.isclose(requested_weight, stored_weight, rel_tol=0.0, abs_tol=1e-12)
        requested_weight = stored_weight

    return profile, requested_weight, weight_overridden


def _check_event_condition_parameters(current: dict[str, Any], stored: Any) -> None:
    if not isinstance(stored, dict):
        return  # Older incomplete contracts remain guarded by the trainer.
    labels = {"dropout": "条件随机丢弃（CFG 锚，condition_dropout）",
              "mask_prob": "条件随机遮罩（condition_mask_prob）",
              "default": "被遮罩控制默认值（condition_default）"}
    differences = [f"{labels.get(key, key)}：checkpoint={stored.get(key)!r}，本次={current.get(key)!r}"
                   for key in sorted(stored.keys() | current.keys()) if stored.get(key) != current.get(key)]
    if differences:
        raise ValueError("条件合同不兼容：\n- " + "\n- ".join(differences)
                         + "\n请点击‘检查 checkpoint’回填原模型参数，或将上述控件设为 checkpoint 的值。"
                         "模型内部 dropout、上下文随机丢弃 context_dropout 与条件随机丢弃是三个独立参数；"
                         "resume 和 finetune 都需要保持当前条件合同。")


def _is_event_family(family: str | None) -> bool:
    """Both event families share the pipeline: audio in, Simai events out."""

    return family in EVENT_FAMILIES


def _requested_model_family(payload: dict[str, Any]) -> str:
    family = str(payload.get("model_family", EVENT_MODEL_FAMILY)).strip().lower()
    if family not in EVENT_FAMILIES | {LEGACY_MODEL_FAMILY, "song_form_v1", "song_form_v2", "chart_stream_v1", COMPOSER_MODEL_FAMILY} | COMPOSER_V2_SCHEMAS.keys():
        raise ValueError("model family 只能是 levare_v1、chart_composer_v2、chart_stream_v1、chart_composer_v1、song_form_v2、song_form_v1、event_v1、event_ctx_v1 或 legacy_frame_v2")
    return family


def _load_checkpoint_payload(path: Path) -> dict[str, Any]:
    # The shared loader uses torch.load and preserves unknown schema fields.
    return load_checkpoint(path, map_location="cpu")


def _generation_capabilities(model_family: str, payload: dict[str, Any]) -> dict[str, bool]:
    """Expose schema-level tools and gate planner controls on a valid contract."""
    detected = checkpoint_capabilities(payload)
    if detected["model_family"] != model_family:
        return {"conflict_detection": False, "conflict_repair": False,
                "rhythm_bias": False, "fine_note_strength": False,
                "local_onset_guidance": False}
    return {
        "conflict_detection": bool(detected["conflict_detection"]),
        "conflict_repair": bool(detected["conflict_repair"]),
        "rhythm_bias": False,
        "fine_note_strength": bool(detected["fine_note_strength"] and not detected["errors"]),
        "local_onset_guidance": bool(_is_event_family(model_family)
                                      and detected.get("local_onset_guidance", False)
                                      and not detected["errors"]),
        "sustained_action_memory": bool(detected.get("sustained_action_memory", False)),
    }


def _checkpoint_model_family(payload: dict[str, Any]) -> str:
    if (payload.get('schema') == 'maichart-composer-event-set-checkpoint-v1'
            and payload.get('family') == COMPOSER_MODEL_FAMILY):
        return COMPOSER_MODEL_FAMILY
    return str(checkpoint_capabilities(payload)["model_family"])


def _checkpoint_inspection(
    checkpoint_path: Path,
    *,
    mode: str,
    manifest: dict[str, Any] | None,
    model_family: str | None = EVENT_MODEL_FAMILY,
) -> dict[str, Any]:
    try:
        payload = _load_checkpoint_payload(checkpoint_path)
    except ValueError as exc:
        return {
            "valid": False,
            "path": str(checkpoint_path),
            "schema": None,
            "checkpoint_kind": None,
            "model_family": None,
            "can_resume": False,
            "can_init": False,
            "model_config": {},
            "data_contract": {},
            "onset_training": {},
            "warnings": [],
            "errors": [str(exc)],
        }

    detected_family = _checkpoint_model_family(payload)
    capabilities = checkpoint_capabilities(payload)
    if detected_family == 'chart_stream_v1':
        from maichart.webui.stream_api import inspect_payload
        result = inspect_payload(payload)
        result.update(path=str(checkpoint_path), data_contract=payload.get('input_contract'), generation_entry='/chart-stream')
        return result
    if detected_family in {"song_form_v1", "song_form_v2"}:
        from maichart.webui.form_api import inspect_form_checkpoint
        result = inspect_form_checkpoint(checkpoint_path)
        result.update({"model_family_label":"全曲事件模型 " + str(result.get("model_family")),
                       "can_resume":bool(result.get("valid")),
                       "can_init":bool(result.get("valid")),
                       "data_contract":result.get("input_contract",{}),
                       "generation_entry":"/"})
        return result
    if detected_family == COMPOSER_MODEL_FAMILY:
        from maichart.composer.checkpoint import inspect_payload
        result = inspect_payload(payload)
        result.update({"path": str(checkpoint_path), "model_family": COMPOSER_MODEL_FAMILY,
                       "can_resume": bool(result.get("can_resume",result.get("valid"))),
                       "can_init": bool(result.get("can_init")),
                       "can_train": bool(result.get("can_train")),
                       "can_generate": bool(result.get("valid")),
                       "generation_entry": "/"})
        return result
    if detected_family == "unknown":
        init_errors = [
            f"无法确认 checkpoint schema {payload.get('schema')!r}；拒绝把未知模型当作旧固定帧或 event_v1。"
        ]
        init_warnings = []
        resume_errors = list(init_errors)
        resume_warnings = []
    elif detected_family in EVENT_FAMILIES:
        init_errors: list[str] = []
        init_warnings: list[str] = []
        if not checkpoint_model_config(payload):
            init_errors.append("event checkpoint 缺少 model_config，无法确认事件模型结构")
        stored_contract = checkpoint_contract(payload)
        if not stored_contract:
            init_warnings.append("event checkpoint 未记录 data_contract；音频与事件词表兼容性需由 event CLI 再检查")
        init_errors.extend(capabilities["errors"])
        if stored_contract.get("target_schema") not in {
            None, EVENT_MODEL_FAMILY, EVENT_CTX_MODEL_FAMILY,
            "maichart-event-v1", "maichart-event-ctx-v1",
        }:
            init_errors.append(
                f"event checkpoint 的 target_schema 是 {stored_contract.get('target_schema')!r}，"
                "不属于任何事件模型族，拒绝作为事件模型加载"
            )
        if (detected_family == EVENT_CTX_MODEL_FAMILY
                and capabilities["model_family"] != EVENT_CTX_MODEL_FAMILY):
            init_errors.append("跨窗口 checkpoint 的 data_contract 缺少 target_schema=event_ctx_v1")
        if detected_family == EVENT_CTX_MODEL_FAMILY:
            init_warnings.append(
                "跨窗口模型（event_ctx_v1）：生成时必须使用同样的 context-beats / audio-margin-beats，"
                "否则窗口切分与训练不一致。生成请用 maichart.generation.event_ctx_cli。"
            )
        # Frame division is not part of the event model's training contract.
        preprocessing = (manifest or {}).get("preprocessing") or {}
        for key in ("sample_rate", "feature_profile", "hop_length"):
            if key in preprocessing and key in stored_contract and preprocessing[key] != stored_contract[key]:
                init_errors.append(f"数据合同 {key} 不兼容：checkpoint={stored_contract[key]}，当前={preprocessing[key]}")
        resume_errors = list(init_errors)
        resume_warnings = list(init_warnings)
        if detected_family == EVENT_CTX_MODEL_FAMILY:
            family_params = stored_contract.get("family_params") or {}
            if ("slide_oversample" in family_params and
                    ("touch_oversample" not in family_params or
                     family_params.get("oversample_policy") not in
                     {"independent_note_types_touch_priority_v1",
                      "independent_note_types_touch_priority_fine_rhythm_v2"})):
                resume_errors.append(
                    "checkpoint 使用旧的 Slide/Touch 合并采样合同，不能普通 resume；请改用 finetune 迁移权重并设置新的 Slide/Touch 倍率。"
                )
        for key in ("optimizer_state_dict", "epoch"):
            if key not in payload:
                resume_errors.append(f"断点缺少 {key}，不能恢复完整训练状态；请使用 finetune")
    else:
        data_contract = _manifest_data_contract(manifest) if manifest else None
        init_errors, init_warnings = compare_checkpoint_contract(
            payload, data_contract=data_contract, mode="finetune",
        )
        resume_errors, resume_warnings = compare_checkpoint_contract(
            payload, data_contract=data_contract, mode="resume",
        )
        init_warnings.append("旧固定帧基线：不是 event 模型。使用 event_v1 必须从头重新训练，不能跨 schema 续训或微调。")
        resume_warnings.append(init_warnings[-1])
    if model_family is not None and detected_family != model_family:
        mismatch = (
            f"跨 schema 加载被拒绝：当前选择 {model_family}，checkpoint 属于 {detected_family}。"
            "旧模型不能转成 event 模型；请从头训练 event_v1，或显式选择旧固定帧基线。"
        )
        init_errors.append(mismatch)
        resume_errors.append(mismatch)
    errors = resume_errors if mode == "resume" else init_errors
    warnings = list(dict.fromkeys((resume_warnings if mode == "resume" else init_warnings)))
    return {
        "valid": not bool(errors),
        "path": str(checkpoint_path),
        "schema": payload.get("schema"),
        "checkpoint_kind": (
            "event_training_checkpoint_v1" if detected_family in EVENT_FAMILIES
            else "unknown" if detected_family == "unknown"
            else checkpoint_kind(payload)
        ),
        "model_family": detected_family,
        # Capability report consumed by the generation panel.  Playability
        # post-processing rides on top of any event checkpoint (it runs after
        # decoding), while the sampling-bias flags need a checkpoint trained on
        # the fine-rhythm target.
        "generation_capabilities": _generation_capabilities(detected_family, payload),
        "capability_errors": capabilities["errors"],
        "model_family_label": (
            "event_ctx_v1 跨窗口事件模型" if detected_family == EVENT_CTX_MODEL_FAMILY
            else "event_v1 事件模型" if detected_family == EVENT_MODEL_FAMILY
            else "未知模型族（拒绝加载）" if detected_family == "unknown"
            else "旧固定帧基线（非 event 模型）"
        ),
        "generation_cli": (
            "maichart.generation.event_ctx_cli" if detected_family == EVENT_CTX_MODEL_FAMILY
            else "maichart.generation.event_cli" if detected_family == EVENT_MODEL_FAMILY
            else "maichart.generation.cli" if detected_family == LEGACY_MODEL_FAMILY
            else None
        ),
        "can_resume": not bool(resume_errors),
        "can_init": not bool(init_errors),
        "epoch": payload.get("epoch", 0),
        "global_step": payload.get("global_step", 0),
        "model_config": checkpoint_model_config(payload),
        "data_contract": checkpoint_contract(payload),
        "onset_training": payload.get("onset_training") or {},
        "action_state_training": payload.get("action_state_training") or {},
        "warnings": warnings,
        "errors": errors,
        "mode": mode,
        "resume_errors": resume_errors,
        "init_errors": init_errors,
    }


def _manifest_data_contract(manifest: dict[str, Any] | None) -> dict[str, Any]:
    preprocessing = (manifest or {}).get("preprocessing") or {}
    return {
        "division": preprocessing.get("division"),
        "sample_rate": preprocessing.get("sample_rate"),
        "feature_profile": "basic_v1",
        "audio_feature_dim": len(AUDIO_FEATURE_KEYS),
        "audio_feature_keys": list(AUDIO_FEATURE_KEYS),
        "condition_keys": list(CONDITION_KEYS),
        "condition_dim": len(CONDITION_KEYS),
        "note_type_vocab": list(DEFAULT_NOTE_TYPES),
        "target_schema": "frame_v2",
    }


def _manifest_processing_errors(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()

    def add(item: dict[str, Any]) -> None:
        key = (
            str(item.get("song_id", "")),
            str(item.get("difficulty_index", "")),
            str(item.get("message", item.get("error", ""))),
        )
        if key not in seen:
            seen.add(key)
            errors.append(item)

    for item in manifest.get("errors") or []:
        if isinstance(item, dict):
            add(item)
    for song in manifest.get("songs") or []:
        if not isinstance(song, dict):
            continue
        for item in song.get("processing_errors") or []:
            if isinstance(item, dict):
                add(item)
        for difficulty in song.get("difficulties") or []:
            if not isinstance(difficulty, dict):
                continue
            item = difficulty.get("processing_error")
            if isinstance(item, dict):
                add({
                    "song_id": song.get("song_id"),
                    "difficulty_index": difficulty.get("difficulty_index"),
                    **item,
                })
    return errors[:100]


def _looks_like_dataset(root: Path) -> bool:
    """Does this folder hold a chart corpus (or an already built manifest)?

    Only the first two levels are probed: the upload layout puts the songs one
    level down, and a manually dropped corpus has them one or two levels down
    (``<version>/<song>/maidata.txt``).  Probing deeper would walk an entire
    corpus on every status request.
    """

    if (root / "training_manifest.json").is_file():
        return True
    for pattern in ("maidata.txt", "*/maidata.txt", "*/*/maidata.txt"):
        if next(root.glob(pattern), None) is not None:
            return True
    return False


def _uploaded_datasets() -> list[dict[str, Any]]:
    """Expose the same discovered and registered library in every UI entry."""
    return _dataset_api().catalog({})[1]["datasets"]


def _resolve_path(value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _required_path(value: Any, label: str, *, must_exist: bool) -> Path:
    if not value:
        raise ValueError(f"缺少 {label} 路径")
    path = _resolve_path(str(value))
    if must_exist and not path.exists():
        raise ValueError(f"{label} 不存在: {path}")
    return path


def _curve_values_equal(left: Any, right: Any) -> bool:
    """Compare curve metadata without rejecting harmless JSON float noise."""

    if left is None or right is None:
        return left is right
    try:
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-6)
    except (TypeError, ValueError):
        return left == right


def _curve_value_text(value: Any) -> str:
    if value is None or value == "":
        return "空"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _curve_condition_differences(saved: Any, current: Any) -> list[str]:
    """Return human-readable condition differences for a learned curve.

    Condition changes are advisory: retain the original prediction snapshot
    and describe changes without preventing use of the saved workload curve.
    """

    if not isinstance(saved, dict):
        return ["曲线缺少 condition 条件快照"]
    if not isinstance(current, dict):
        return ["当前生成条件无效"]
    differences: list[str] = []
    for key, label in (("level", "等级"), ("difficulty", "difficulty")):
        if key in saved and key in current and not _curve_values_equal(saved[key], current[key]):
            differences.append(f"{label} {_curve_value_text(saved[key])}→{_curve_value_text(current[key])}")
        elif key not in saved:
            differences.append(f"曲线缺少 {label} 元数据")
    for section, label in (("radar", "Radar"), ("style", "Style")):
        saved_values = saved.get(section)
        current_values = current.get(section)
        if not isinstance(saved_values, dict) or not isinstance(current_values, dict):
            differences.append(f"{label} 条件快照缺失")
            continue
        for key in sorted(set(saved_values) | set(current_values)):
            if key not in saved_values:
                differences.append(f"{label}.{key} 曲线缺失")
            elif key not in current_values:
                differences.append(f"当前缺少 {label}.{key}")
            elif not _curve_values_equal(saved_values[key], current_values[key]):
                differences.append(
                    f"{label}.{key} {_curve_value_text(saved_values[key])}→{_curve_value_text(current_values[key])}"
                )
    return differences


def _learned_curve_timing_differences(curve: dict[str, Any], payload: dict[str, Any],
                                      tempo_map_hash: str | None) -> list[str]:
    differences = []
    if not _curve_values_equal(curve.get("first", 0), payload.get("first", 0)):
        differences.append(f"first {_curve_value_text(curve.get('first', 0))}→{_curve_value_text(payload.get('first', 0))}")
    if tempo_map_hash is None:
        saved_mode = str(curve.get("tempo_mode", "constant"))
        current_mode = str(payload.get("tempo_mode", "constant"))
        if saved_mode != current_mode:
            differences.append(f"节拍模式 {saved_mode}→{current_mode}")
        current_bpm = payload.get("bpm")
        current_bpm = None if current_bpm in {None, ""} else float(current_bpm)
        if "bpm_input" in curve:
            saved_bpm = curve.get("bpm_input")
            if not _curve_values_equal(saved_bpm, current_bpm):
                differences.append(f"BPM {_curve_value_text(saved_bpm)}→{_curve_value_text(current_bpm)}")
        elif current_bpm is not None and not _curve_values_equal(curve.get("bpm"), current_bpm):
            differences.append(f"BPM {_curve_value_text(curve.get('bpm'))}→{_curve_value_text(current_bpm)}")
    return differences


def _safe_filename(value: str) -> str:
    name = PurePosixPath((value or "upload.bin").replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9_.()\-\u4e00-\u9fff ]+", "_", name).strip(" .")
    return name or "upload.bin"


def _resolve_condition_profile(payload: dict[str, Any]) -> Path | None:
    """Find the corpus condition profile for a generation request.

    Explicit path first, then ``condition_profile.json`` next to the training
    manifest the user is working with.  Returns ``None`` when there is none, in
    which case the generator keeps its old 0.5 defaults.
    """

    explicit = payload.get("condition_profile")
    if explicit not in {None, ""}:
        path = _resolve_path(explicit)
        if not path.is_file():
            raise ValueError(f"条件基线档案不存在：{path}")
        return path
    for key in ("manifest", "training_manifest"):
        value = payload.get(key)
        if value in {None, ""}:
            continue
        candidate = _resolve_path(value).parent / "condition_profile.json"
        if candidate.is_file():
            return candidate
    return None


def _preprocess_args(payload: dict[str, Any], *, raw_root: Path, cache_dir: Path, output: Path,
                     model_family: str) -> list[str]:
    """Arguments for the preprocessing stage, shared by the two entry points."""

    if _is_event_family(model_family) or model_family in {"song_form_v1", "song_form_v2", "chart_stream_v1", COMPOSER_MODEL_FAMILY} | COMPOSER_V2_SCHEMAS.keys():
        # song_form consumes the event source manifest and exact chart/audio
        # caches. It must never invoke the legacy fixed-frame builder.
        args = [
            "-m", "maichart.training.prepare_events", str(raw_root),
            "--cache-dir", str(cache_dir), "-o", str(output),
            "--sample-rate", str(int(payload.get("sample_rate", 22050))),
        ]
        if payload.get("limit"):
            args.extend(["--limit", str(int(payload["limit"]))])
        if payload.get("force"):
            args.append("--force")
        return args
    args = [
        "-m", "maichart.cli", "preprocess", "build", str(raw_root),
        "--cache-dir", str(cache_dir), "-o", str(output),
        "--division", str(int(payload.get("division", 16))),
        "--sample-rate", str(int(payload.get("sample_rate", 22050))),
    ]
    if payload.get("limit"):
        args.extend(["--limit", str(int(payload["limit"]))])
    if payload.get("skip_audio"):
        args.append("--skip-audio")
    if payload.get("skip_alignment"):
        args.append("--skip-alignment")
    if payload.get("force"):
        args.append("--force")
    return args


def _default_gold_out_dir(manifest: Path) -> Path:
    """Where gold manifests go by default.

    ``<dataset>/gold_set`` -- deliberately *not* ``<dataset>/gold``, which is the
    folder users put their gold charts in (writing the outputs there mixed inputs
    with outputs).  If the manifest already sits in a gold output folder (the UI
    points the training manifest at ``pretrain_manifest.json`` after a build),
    keep writing there instead of nesting another level, which is how
    ``gold/gold/gold`` and its unusable paths came about.
    """

    parent = manifest.parent
    markers = ("gold_val_manifest.json", "gold_finetune_manifest.json", "pretrain_manifest.json")
    if any((parent / name).is_file() for name in markers):
        return parent
    return parent / "gold_set"


def _default_gold_root(manifest: Path, raw_root: Any) -> Path:
    """Where the gold charts live by default: ``<dataset root>/gold``.

    The dataset root is the raw folder the manifest was built from, so adding a
    ``gold`` folder next to the songs is all a user has to do.
    """

    if raw_root not in {None, ""}:
        return _resolve_path(raw_root) / "gold"
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        source_root = data.get("source_root")
    except (OSError, ValueError):
        source_root = None
    if source_root:
        candidate = Path(str(source_root))
        if not candidate.is_absolute():
            candidate = manifest.parent / candidate
        return candidate.resolve() / "gold"
    return manifest.parent / "gold"


def _resolve_seed(payload: dict[str, Any]) -> tuple[int, bool]:
    """Return ``(seed, randomized)`` for a train or generate request.

    An empty or absent seed draws a fresh one, so repeated runs are genuinely
    different draws instead of replaying the hard-coded 42 every time.  Any
    explicit integer is honoured verbatim, which is what makes a good draw
    reproducible.  The resolved value is recorded on the task (and in the
    checkpoint and generation report) so nothing is lost.
    """

    raw = payload.get("seed")
    if raw is None or (isinstance(raw, str) and raw.strip().lower() in {"", "random", "randomize", "rand"}):
        return secrets.randbelow(2**31 - 1), True
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"随机种子必须是整数，或留空表示每次随机：{raw!r}") from None
    if value < 0:
        raise ValueError("随机种子不能为负数")
    return value, False


def _candidate_path(path: Path, index: int, count: int) -> Path:
    if count == 1:
        return path
    return path.with_name(f"{path.stem}_candidate_{index + 1:03d}{path.suffix}")


def _multipart_boundary(content_type: str) -> bytes:
    match = re.search(r"boundary=(?:\"([^\"]+)\"|([^;]+))", content_type)
    if not match:
        raise ValueError("上传请求缺少 multipart boundary")
    return (match.group(1) or match.group(2)).strip().encode("utf-8")


_MULTIPART_CHUNK = 1024 * 1024
_MULTIPART_FIELD_MAX = 256 * 1024
_MULTIPART_HEADER_MAX = 64 * 1024


def _parse_multipart_stream(rfile, boundary: bytes, length: int, tmpdir: Path) -> dict[str, Any]:
    """Parse ``multipart/form-data`` without holding the body in memory.

    File parts are written straight into ``tmpdir`` and returned as
    ``(filename, Path)``; ordinary form fields stay in memory.  Buffering the
    whole body (the previous implementation) made large dataset uploads fail
    in the browser with "Failed to fetch" because the server stalled while
    gigabytes accumulated in RAM.
    """

    delimiter = b"\r\n--" + boundary
    opening = b"--" + boundary
    fields: dict[str, Any] = {}
    buf = bytearray()
    remaining = int(length)

    def fill() -> bool:
        nonlocal remaining
        if remaining <= 0:
            return False
        chunk = rfile.read(min(_MULTIPART_CHUNK, remaining))
        if not chunk:
            return False
        buf.extend(chunk)
        remaining -= len(chunk)
        return True

    # Skip the preamble and consume the first boundary line.
    while True:
        index = buf.find(opening)
        if index >= 0:
            del buf[:index + len(opening)]
            break
        excess = len(buf) - (len(opening) - 1)
        if excess > 0:
            del buf[:excess]
        if not fill():
            raise ValueError("上传数据被截断：找不到 multipart 起始边界")

    while True:
        # Right after a boundary line: "--" ends the body, otherwise a CRLF
        # precedes the next part's headers.
        while len(buf) < 2:
            if not fill():
                raise ValueError("上传数据被截断：boundary 之后没有数据")
        if buf.startswith(b"--"):
            break
        if buf.startswith(b"\r\n"):
            del buf[:2]
        while b"\r\n\r\n" not in buf:
            if len(buf) > _MULTIPART_HEADER_MAX:
                raise ValueError("multipart part 头过大")
            if not fill():
                raise ValueError("上传数据被截断：part 头不完整")
        header_bytes, _, rest = bytes(buf).partition(b"\r\n\r\n")
        buf = bytearray(rest)
        headers = BytesParser(policy=email_default).parsebytes(header_bytes + b"\r\n\r\n")
        disposition = str(headers.get("Content-Disposition", ""))
        name_match = re.search(r'name="([^"]+)"', disposition)
        filename_match = re.search(r'filename="([^"]*)"', disposition)
        name = name_match.group(1) if name_match else None
        keep_tail = len(delimiter) - 1

        if filename_match and name is not None:
            destination = tmpdir / f"part-{len(fields):04d}-{_safe_filename(filename_match.group(1))}"
            with open(destination, "wb") as stream:
                while True:
                    index = buf.find(delimiter)
                    if index >= 0:
                        stream.write(buf[:index])
                        del buf[:index + len(delimiter)]
                        break
                    if not fill():
                        raise ValueError("上传数据被截断：文件部分不完整")
                    # A delimiter can arrive wholly inside the bytes just read,
                    # so search again before flushing anything.
                    index = buf.find(delimiter)
                    if index >= 0:
                        stream.write(buf[:index])
                        del buf[:index + len(delimiter)]
                        break
                    # Flush everything that cannot be the head of a delimiter
                    # straddling the chunk edge; keep only a short tail.
                    if len(buf) > keep_tail:
                        stream.write(buf[:len(buf) - keep_tail])
                        del buf[:len(buf) - keep_tail]
            fields[name] = (filename_match.group(1), destination)
        else:
            data = bytearray()
            while True:
                index = buf.find(delimiter)
                if index >= 0:
                    data += buf[:index]
                    del buf[:index + len(delimiter)]
                    break
                if not fill():
                    raise ValueError("上传数据被截断：表单字段不完整")
                index = buf.find(delimiter)
                if index >= 0:
                    data += buf[:index]
                    del buf[:index + len(delimiter)]
                    break
                if len(buf) > keep_tail:
                    data += buf[:len(buf) - keep_tail]
                    del buf[:len(buf) - keep_tail]
                if len(data) > _MULTIPART_FIELD_MAX:
                    raise ValueError("multipart 表单字段过大")
            if name is not None:
                fields[name] = bytes(data).decode("utf-8", errors="replace")

    # Drain the trailer (usually just the final CRLF) so the socket is clean.
    while remaining > 0:
        chunk = rfile.read(min(_MULTIPART_CHUNK, remaining))
        if not chunk:
            break
        remaining -= len(chunk)
    return fields


def _extract_dataset_zip(source: Path, final_root: Path) -> Path:
    """Extract into a staging directory, then rename it into place atomically.

    The staging name (``.tmp-<id>``) never matches the ``[a-f0-9]{8}`` pattern
    the UI lists, so a half-extracted dataset can never be selected for
    preprocessing; the rename is the single moment the dataset becomes usable.
    """

    final_root.parent.mkdir(parents=True, exist_ok=True)
    staging = final_root.parent / f".tmp-{final_root.name}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        staging_root = staging.resolve()
        with zipfile.ZipFile(source) as archive:
            for member in archive.infolist():
                destination = (staging / member.filename).resolve()
                if not _is_relative_to(destination, staging_root):
                    raise ValueError("数据集压缩包包含越界路径")
            archive.extractall(staging)
        if final_root.exists():
            shutil.rmtree(final_root)
        staging.rename(final_root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final_root


_EXTRACTIONS_LOCK = threading.Lock()
_EXTRACTIONS: dict[str, dict[str, Any]] = {}
_EXTRACTION_KEEP_SECONDS = 3600


def _start_extraction(stored: Path, final_root: Path, upload_id: str) -> None:
    """Extract in a background thread; the UI polls /api/status for progress.

    Extraction of a multi-GB ZIP takes minutes.  Doing it inside the request
    (the previous behaviour) kept the browser waiting with no data flowing,
    which is another way large uploads die with "Failed to fetch".
    """

    with _EXTRACTIONS_LOCK:
        stale = [
            key for key, value in _EXTRACTIONS.items()
            if value.get("status") in {"done", "failed"}
            and time.time() - float(value.get("finished", 0.0)) > _EXTRACTION_KEEP_SECONDS
        ]
        for key in stale:
            _EXTRACTIONS.pop(key, None)
        _EXTRACTIONS[upload_id] = {
            "status": "extracting", "name": stored.name,
            "path": str(final_root), "started": time.time(),
        }

    def _worker() -> None:
        try:
            _extract_dataset_zip(stored, final_root)
            with _EXTRACTIONS_LOCK:
                _EXTRACTIONS[upload_id].update(status="done", finished=time.time())
        except BaseException as exc:  # reported verbatim in /api/status
            with _EXTRACTIONS_LOCK:
                _EXTRACTIONS[upload_id].update(status="failed", error=str(exc), finished=time.time())

    threading.Thread(target=_worker, name=f"extract-{upload_id}", daemon=True).start()


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
