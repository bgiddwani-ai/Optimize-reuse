"""Validate the file CLI and retain a precise diagnostic of the FP16 rejection."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

from reuse_accel.dataset import output_name, read_audio, read_manifest
from reuse_accel.quality import waveform_delta


rows = read_manifest("data/eval/manifest.jsonl")
row = next(r for r in rows if r["sample_rate"] == 16000 and r["duration"] == 5)
out = Path("artifacts/samples")
out.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "reuse_accel.enhance", row["noisy"],
                str(out / "enhanced.wav")], check=True)
y, rate = sf.read(out / "enhanced.wav", dtype="float32")
variant = Path("artifacts/selected-variant.txt").read_text().strip()
expected = np.load(Path(f"artifacts/results/hybrid-{variant}-eager/audio") / output_name(row["id"]))
delta = waveform_delta(expected, y)
assert rate == row["sample_rate"] and len(y) == row["samples"]
assert delta["output_snr_db"] >= 60, "File CLI differs from the qualified candidate"
result = {"passed": True, "input_id": row["id"], "sample_rate": rate,
          "samples": len(y), "subtype": sf.info(out / "enhanced.wav").subtype,
          "output_float32_sha256": hashlib.sha256(y.tobytes()).hexdigest(),
          "versus_qualified_output": delta}
Path("reports/cli_validation.json").write_text(json.dumps(result, indent=2) + "\n")

import torch
from reuse_accel.runtime import Enhancer
first = rows[0]
audio, rate = read_audio(first["noisy"])
model = Enhancer("artifacts/upstream", "torch", "fp16")
prediction = model(torch.from_numpy(audio[None]).cuda(), rate).cpu().numpy()
diagnostic = {"input_id": first["id"], "precision": "fp16", "backend": "torch",
              "input_shape": [1, len(audio)], "output_shape": list(prediction.shape),
              "nonfinite_samples": int((~np.isfinite(prediction)).sum()),
              "finite": bool(np.isfinite(prediction).all()),
              "scope": "One deterministic diagnostic input; see original failed full-matrix warmup log"}
Path("reports/fp16_validation.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
print(json.dumps({"cli": result, "fp16": diagnostic}, indent=2))
