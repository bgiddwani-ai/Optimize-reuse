"""Reproduce the FP32 base and selected BF16 performant fixed-shape policy."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmark_config import FIXED


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--manifest', default='data/eval/manifest.jsonl')
    p.add_argument('--snapshot', default='artifacts/upstream')
    p.add_argument('--output', default='artifacts/offline-l40s')
    args = p.parse_args()
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        p.error('Choose an empty output directory to preserve previous evidence')
    out.mkdir(parents=True, exist_ok=True)
    history = []
    environment = {**os.environ, 'PYTHONPATH': str(Path.cwd())}

    def run(name, command):
        with (out / (name + '.log')).open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        history.append({'name': name, 'command': command, 'returncode': result.returncode})
        (out / 'commands.json').write_text(json.dumps(history, indent=2) + '\n')
        print(name, result.returncode, flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)

    # Keep the recorded runs' three buckets per process and warmup order.
    # Reporting compares only the duration(s) selected in FIXED.
    for name in FIXED:
        base = name == 'reference'
        fused = 'fused' in name
        command = [sys.executable, '-m', 'reuse_accel.offline', '--manifest', args.manifest,
                   '--snapshot', args.snapshot, '--sample-rate', '16000', '--seconds', '1', '5', '10',
                   '--backend', 'torch', '--precision', 'fp32' if base else 'bf16',
                   '--graph', 'none' if base else 'audio', '--batch-size', '2' if fused else '1',
                   '--load-repeats', '4', '--trials', '3', '--warmup', '3',
                   '--output', str(out / name)]
        if not base:
            command += ['--cudnn-benchmark']
        if fused:
            command += ['--fused-bidirectional']
        run(name, command)
        if not base:
            run(name + '-quality', [sys.executable, '-m', 'reuse_accel.quality',
                                   '--reference', str(out / 'reference'), '--candidate', str(out / name),
                                   '--perceptual', '--output', str(out / (name + '-quality.json'))])


if __name__ == '__main__':
    main()
