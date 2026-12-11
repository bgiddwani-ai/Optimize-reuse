"""Measure complete jobs with 24 distinct 16 kHz lengths spanning 1–10 seconds."""
import json
import os
from pathlib import Path
import subprocess
import sys

import soundfile as sf

from reuse_accel.dataset import read_audio, read_manifest


def main():
    root = Path("data/variable16k")
    root.mkdir(parents=True, exist_ok=True)
    sources = [r for r in read_manifest("data/eval/manifest.jsonl")
               if r["sample_rate"] == 16000 and r["samples"] == 160000]
    rows = []
    for index in range(24):
        source = sources[index % len(sources)]
        samples = min(160000, round(16000 + 144000 * index / 23) + index % 7)
        identifier = source["id"] + f"-variable-{samples}"
        for key in ("noisy", "clean"):
            audio, rate = read_audio(source[key])
            sf.write(root / (identifier + f"-{key}.wav"), audio[:samples], rate, subtype="FLOAT")
        rows.append({"id": identifier, "noisy": identifier + "-noisy.wav",
                     "clean": identifier + "-clean.wav", "sample_rate": 16000,
                     "source_id": source["id"], "samples": samples})
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "provenance.json").write_text(json.dumps({
        "scope": "24 distinct lengths cropped from the eight existing 16 kHz/10 s paired inputs",
        "independence": "reuses original speakers/noise conditions; no claim of 24 independent sources",
        "temporal_padding": False, "source_manifest": "data/eval/manifest.jsonl"}, indent=2) + "\n")
    out = Path("artifacts/variable-l40s")
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(Path.cwd())}
    history = []

    def run(name, cmd):
        with (out / (name + ".log")).open("w") as stream:
            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
        history.append({"name": name, "command": cmd, "returncode": result.returncode})
        (out / "commands.json").write_text(json.dumps(history, indent=2) + "\n")
        print(name, result.returncode, flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)

    for name, precision, graph, warmup, fused in (
            ("reference", "fp32", "none", 0, False),
            ("bf16-eager", "bf16", "none", 0, False),
            ("bf16-fused-eager", "bf16", "none", 0, True),
            ("bf16-fused-audio", "bf16", "audio", 1, True)):
        cmd = [sys.executable, "-m", "reuse_accel.offline", "--manifest", str(manifest),
               "--precision", precision, "--graph", graph, "--warmup", str(warmup),
               "--trials", "1", "--batch-size", "1", "--export-wav", "--output", str(out / name)]
        if fused:
            cmd += ["--fused-bidirectional"]
        run(name, cmd)
        if name != "reference":
            run(name + "-quality", [sys.executable, "-m", "reuse_accel.quality", "--reference", str(out / "reference"),
                                   "--candidate", str(out / name), "--perceptual", "--output", str(out / (name + "-quality.json"))])


if __name__ == "__main__":
    main()
