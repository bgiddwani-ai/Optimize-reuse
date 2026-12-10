"""Manifest validation and matched input loading."""
import hashlib
import json
from pathlib import Path

import numpy as np


def read_audio(path):
    import soundfile as sf
    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] != 1:
        raise ValueError(f"Only mono audio is supported: {path}")
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite input audio: {path}")
    return data[:, 0], rate


def read_manifest(path):
    path = Path(path).resolve()
    rows, ids = [], set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in ids:
            raise ValueError(f"Duplicate audio ID: {row['id']}")
        ids.add(row["id"])
        row["noisy"] = str((path.parent / row["noisy"]).resolve())
        audio, rate = read_audio(row["noisy"])
        row["samples"], row["sample_rate"] = len(audio), rate
        row["duration"] = len(audio) / rate
        row["input_sha256"] = hashlib.sha256(Path(row["noisy"]).read_bytes()).hexdigest()
        if row.get("clean"):
            row["clean"] = str((path.parent / row["clean"]).resolve())
            clean, clean_rate = read_audio(row["clean"])
            if clean_rate != rate or len(clean) != len(audio):
                raise ValueError(f"Clean/noisy alignment mismatch: {row['id']}")
            row["clean_sha256"] = hashlib.sha256(Path(row["clean"]).read_bytes()).hexdigest()
        rows.append(row)
    if not rows:
        raise ValueError("Empty manifest")
    return rows


def output_name(identifier):
    return hashlib.sha256(str(identifier).encode()).hexdigest()[:24] + ".npy"
