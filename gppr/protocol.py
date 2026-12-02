"""Frame protocol integrity checks needed by GPPR training."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

METERS_PER_NORM = 32.0
FRAME_FILES = ("train_frames.json", "val_frames.json", "test_frames.json")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_protocol(protocol_dir, metadata_csv):
    protocol_dir = Path(protocol_dir).resolve()
    manifest_path = protocol_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != 3 or manifest.get("protocol") != "frame":
        raise ValueError("Expected V3 frame protocol")
    if float(manifest.get("meters_per_norm", -1)) != METERS_PER_NORM:
        raise ValueError("Protocol scale differs from 32 metres per normalized unit")
    if sha256_file(metadata_csv) != manifest["metadata_sha256"]:
        raise ValueError("Metadata SHA-256 differs from protocol manifest")
    # The original manifest also lists cooperative pair files. GPPR's single-view
    # trainer uses only frame indices, so those pair files are omitted here.
    for name in FRAME_FILES:
        if sha256_file(protocol_dir / name) != manifest["files_sha256"][name]:
            raise ValueError(f"Frame split SHA-256 mismatch: {name}")
    return protocol_dir, manifest, sha256_file(manifest_path)


def load_frames(protocol_dir, split):
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")
    return json.loads((Path(protocol_dir) / f"{split}_frames.json").read_text(encoding="utf-8"))


def atomic_json_dump(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)
