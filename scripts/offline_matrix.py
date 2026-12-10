"""Run isolated offline candidates, retain failures, and require paired quality gates."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--manifest", default="data/eval/manifest.jsonl")
    p.add_argument("--snapshot", default="artifacts/upstream")
    p.add_argument("--output", default="artifacts/offline")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--load-repeats", type=int, default=4)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--engines", help="Optional hybrid engines; unsupported shapes are retained as failures")
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "matrix.json").exists():
        p.error("Output already contains a matrix; choose a fresh directory to preserve evidence")
    environment = {**os.environ, "PYTHONPATH": str(Path.cwd())}
    commands = []

    def run(name, command):
        with (out / (name + ".log")).open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        commands.append({"name": name, "command": command, "returncode": result.returncode})
        (out / "matrix.json").write_text(json.dumps(commands, indent=2) + "\n")
        print(name, result.returncode, flush=True)
        return result.returncode == 0

    def benchmark(name, backend, precision, graph, batch):
        cmd = [sys.executable, "-m", "reuse_accel.offline", "--manifest", args.manifest,
               "--snapshot", args.snapshot, "--sample-rate", "16000", "--seconds", "1", "5", "10",
               "--backend", backend, "--precision", precision, "--graph", graph,
               "--batch-size", str(batch), "--load-repeats", str(args.load_repeats),
               "--trials", str(args.trials), "--output", str(out / name)]
        if backend == "hybrid":
            cmd += ["--engines", args.engines]
        return run(name, cmd)

    if not benchmark("reference", "torch", "fp32", "none", 1):
        raise SystemExit("FP32 reference failed; no candidate can be qualified")
    candidates = [("torch", batch, graph) for batch in args.batch_sizes
                  for graph in ("none", "core", "audio")]
    if args.engines:
        candidates += [("hybrid", 1, graph) for graph in ("none", "core", "audio")]
    for backend, batch, graph in candidates:
        name = f"{backend}-bf16-{graph}-b{batch}"
        if benchmark(name, backend, "bf16", graph, batch):
            run(name + "-quality", [sys.executable, "-m", "reuse_accel.quality",
                                   "--reference", str(out / "reference"), "--candidate", str(out / name),
                                   "--perceptual", "--output", str(out / (name + "-quality.json"))])
    # A failed or OOM candidate is evidence, not a reason to discard the sweep.
    # No automatic deployment or selection occurs without measured quality.


if __name__ == "__main__":
    main()
