"""Local, pinned checkpoint loading; no implicit Hub requests at inference time."""
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file

from . import MODEL_REVISION


def load_model(snapshot, device="cuda"):
    snapshot = Path(snapshot).resolve()
    provenance = json.loads((snapshot / "snapshot.json").read_text())
    if provenance["revision"] != MODEL_REVISION:
        raise ValueError("Model revision differs from this repository's pinned revision")
    sys.path.insert(0, str(snapshot))
    from models.generator_SEMamba_time_d4 import SEMamba
    cfg = json.loads((snapshot / "config.json").read_text())
    model = SEMamba(cfg)
    model.load_state_dict(load_file(str(snapshot / "model.safetensors")), strict=True)
    return model.eval().to(device), cfg


def configure():
    # A strict FP32 reference; do not quietly enable TF32 on only one backend.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(2026)
