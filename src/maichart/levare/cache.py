"""Small derived arrays alongside the existing audio and parsed-chart caches."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np


def _read_valid(destination, valid):
    try:
        with np.load(destination, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if valid(arrays):
            return arrays
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
        pass
    return None


def read_or_build(root, schema, identity, build, valid):
    if not root or identity is None:
        return build()
    encoded = json.dumps(identity, sort_keys=True, default=str).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    directory = Path(root) / 'levare' / schema / digest[:2]
    destination = directory / (digest + '.npz')
    cached = _read_valid(destination, valid)
    if cached is not None:
        return cached
    arrays = build()
    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            np.savez(stream, **arrays)
        for delay in (0.05, 0.1, 0.2, None):
            try:
                os.replace(temporary, destination)
                return arrays
            except OSError as exc:
                if getattr(exc, 'winerror', None) not in (5, 32, 33):
                    raise
                # Another worker can publish this key and open it before we replace it.
                cached = _read_valid(destination, valid)
                if cached is not None:
                    return cached
                if delay is None:
                    raise
                time.sleep(delay)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
