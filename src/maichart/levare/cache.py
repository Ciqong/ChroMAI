"""Small derived arrays alongside the existing audio and parsed-chart caches."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np


def read_or_build(root, schema, identity, build, valid):
    if not root or identity is None:
        return build()
    encoded = json.dumps(identity, sort_keys=True, default=str).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    directory = Path(root) / 'levare' / schema / digest[:2]
    destination = directory / (digest + '.npz')
    try:
        with np.load(destination, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if valid(arrays):
            return arrays
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
        pass
    arrays = build()
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open('wb') as stream:
            np.savez(stream, **arrays)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return arrays
