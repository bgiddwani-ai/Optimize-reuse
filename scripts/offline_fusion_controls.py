"""Matched eager autotuning controls and profiler-guided Triton fusion candidates."""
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
    args = p.parse_args()
    out = Path(args.results)
    history = []
    env = {**os.environ, "PYTHONPATH": str(Path.cwd())}

    def run(name, cmd):
        with (out / (name + ".log")).open("w") as stream:
            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
        history.append({"name": name, "command": cmd, "returncode": result.returncode})
        (out / "fusion-controls.json").write_text(json.dumps(history, indent=2) + "\n")
        print(name, result.returncode, flush=True)
        return result.returncode == 0

    if not run("fused-math", [sys.executable, "scripts/fused_check.py", "--output", str(out / "fused-math.json")]):
        raise SystemExit("Triton join failed its bitwise math check")
    for graph, batch, fused in ([('none', b, False) for b in (1, 2, 4)] +
                                [('audio', b, True) for b in (1, 2)]):
        name = f"torch-bf16-{graph}-{'fused-' if fused else ''}tuned-b{batch}"
        cmd = [sys.executable, "-m", "reuse_accel.offline", "--manifest", args.manifest,
               "--precision", "bf16", "--graph", graph, "--cudnn-benchmark",
               "--batch-size", str(batch), "--load-repeats", "4", "--trials", "3",
               "--seconds", "1", "5", "10", "--output", str(out / name)]
        if fused:
            cmd += ["--fused-bidirectional"]
        if run(name, cmd):
            run(name + "-quality", [sys.executable, "-m", "reuse_accel.quality",
                                   "--reference", str(out / "reference"), "--candidate", str(out / name),
                                   "--perceptual", "--output", str(out / (name + "-quality.json"))])


if __name__ == "__main__":
    main()
