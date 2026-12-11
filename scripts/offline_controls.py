"""Add isolated autotuning/TensorRT controls and qualify completed partial buckets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--results", default="artifacts/offline-l40s")
    p.add_argument("--manifest", default="data/eval/manifest.jsonl")
    p.add_argument("--engines", default="artifacts/engines/bf16-offline")
    args = p.parse_args()
    root = Path(args.results)
    history = []
    env = {**os.environ, "PYTHONPATH": str(Path.cwd())}

    def run(name, cmd):
        with (root / (name + ".log")).open("w") as stream:
            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
        history.append({"name": name, "command": cmd, "returncode": result.returncode})
        (root / "controls.json").write_text(json.dumps(history, indent=2) + "\n")
        print(name, result.returncode, flush=True)

    for backend, graph, batch, tuned in ([("torch", "audio", b, True) for b in (1, 2)] +
                                         [("hybrid", g, b, False) for b in (1, 2)
                                          for g in ("none", "core", "audio")]):
        name = f"{backend}-bf16-{graph}-{'tuned-' if tuned else ''}b{batch}"
        cmd = [sys.executable, "-m", "reuse_accel.offline", "--manifest", args.manifest,
               "--precision", "bf16", "--backend", backend, "--graph", graph,
               "--seconds", "1", "5", "10", "--batch-size", str(batch),
               "--load-repeats", "4", "--trials", "3", "--output", str(root / name)]
        if backend == "hybrid":
            cmd += ["--engines", args.engines]
        if tuned:
            cmd += ["--cudnn-benchmark"]
        run(name, cmd)
    # The benchmark checkpoints only complete buckets. Match their exact IDs to
    # the reference even if a later bucket failed; the failed attempt remains in
    # matrix.json/controls.json. Never treat unmeasured durations as qualified.
    reference = root / "reference"
    reference_rows = [json.loads(s) for s in (reference / "requests.jsonl").read_text().splitlines()]
    for summary in sorted(root.glob("*/summary.json")):
        candidate = summary.parent
        if candidate == reference or (root / (candidate.name + "-quality.json")).exists():
            continue
        ids = {json.loads(s)["id"] for s in (candidate / "requests.jsonl").read_text().splitlines()}
        matched = root / "reference-subsets" / candidate.name
        matched.mkdir(parents=True, exist_ok=True)
        subset = [{**row, "output": str((reference / row["output"]).resolve())}
                  for row in reference_rows if row["id"] in ids]
        (matched / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in subset))
        run(candidate.name + "-quality", [sys.executable, "-m", "reuse_accel.quality",
                                         "--reference", str(matched), "--candidate", str(candidate),
                                         "--perceptual", "--output", str(root / (candidate.name + "-quality.json"))])


if __name__ == "__main__":
    main()
