"""Recover the official Beat This weights used by automatic tempo detection."""
from __future__ import annotations

import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen


CHECKPOINT_URL = 'https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt'
CHECKPOINT_SHA256 = '8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331'
CHECKPOINT_BYTES = 81_058_141
DOWNLOAD_SECONDS = 120
RETRY_SECONDS = 60


def automatic_setup_disabled():
    return any(os.environ.get(name, '').strip().lower() in {'1', 'true', 'yes', 'on'}
               for name in ('MAICHART_BEAT_THIS_OFFLINE', 'HF_HUB_OFFLINE'))


def _matches_checkpoint(path):
    if not path.is_file() or path.stat().st_size != CHECKPOINT_BYTES:
        return False
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(256 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest() == CHECKPOINT_SHA256


def _download_checkpoint(path):
    deadline = time.monotonic() + DOWNLOAD_SECONDS
    size = 0
    digest = hashlib.sha256()
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.', suffix='.tmp')
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            with urlopen(CHECKPOINT_URL, timeout=10) as response:
                while chunk := response.read1(256 * 1024):
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Beat This 权重下载超时')
                    size += len(chunk)
                    if size > CHECKPOINT_BYTES:
                        raise ValueError('Beat This 权重超过预期大小')
                    digest.update(chunk)
                    stream.write(chunk)
            if size != CHECKPOINT_BYTES or digest.hexdigest() != CHECKPOINT_SHA256:
                raise ValueError('Beat This 权重校验失败')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def restore_checkpoint(path):
    """Let simultaneous jobs share one verified download and a short failure cooldown."""
    if automatic_setup_disabled():
        return {'status': 'disabled', 'reason': '已关闭 Beat This 在线修复'}
    try:
        # FileLock is also used by PyTorch and is installed with the music extra.
        from filelock import FileLock, Timeout
    except ImportError as error:
        return {'status': 'failed', 'reason': str(error)}
    retry_log = path.with_suffix('.repair-error.txt')
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path.with_suffix('.repair.lock')), timeout=DOWNLOAD_SECONDS + 15):
            if _matches_checkpoint(path):
                return {'status': 'ready'}
            # File and process clocks can disagree slightly on Windows.
            if retry_log.is_file() and abs(time.time() - retry_log.stat().st_mtime) < RETRY_SECONDS:
                return {'status': 'failed', 'reason': retry_log.read_text(encoding='utf-8')}
            print('正在准备 Beat This 节拍检测权重（首次约 81 MB）…', flush=True)
            try:
                _download_checkpoint(path)
            except (OSError, ValueError, HTTPException) as error:
                reason = str(error)
                retry_log.write_text(reason, encoding='utf-8')
                return {'status': 'failed', 'reason': reason}
            retry_log.unlink(missing_ok=True)
            return {'status': 'restored'}
    except (OSError, Timeout) as error:
        return {'status': 'failed', 'reason': str(error)}
