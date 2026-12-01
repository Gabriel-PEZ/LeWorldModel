"""SHA-256 digests used by experiment provenance checks."""

import hashlib
from pathlib import Path

import torch


def sha256_file(path):
    """Hash the raw file bytes without loading the entire file into memory."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def model_hash(model):
    """Hash state-dict entries in their original order, including buffers."""
    h = hashlib.sha256()
    for key, val in model.state_dict().items():
        h.update(key.encode())
        h.update(str((val.dtype, tuple(val.shape))).encode())
        h.update(val.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
