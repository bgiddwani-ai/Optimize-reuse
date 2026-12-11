"""Publish only selected base/performant metadata; retain original raw run bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from benchmark_config import ROOTS, configurations

MEASURED_SOURCES = ('reuse_accel/audio.py', 'reuse_accel/runtime.py', 'reuse_accel/offline_graph.py',
                    'reuse_accel/offline.py', 'reuse_accel/fused.py', 'reuse_accel/model.py',
                    'reuse_accel/client_benchmark.py', 'triton/reuse/1/model.py')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', default='reports/offline-l40s')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # Refuse stale broad-sweep raw metadata by replacing the generated subtree.
    raw = out / 'raw'
    if raw.exists():
        shutil.rmtree(raw)

    def copy(source, target):
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    for kind, directory in ROOTS.items():
        root = Path('artifacts') / directory
        for name in configurations(kind):
            for filename in ('summary.json', 'requests.jsonl'):
                source = root / name / filename
                copy(source, raw / kind / name / filename)
            for suffix in ('.log', '-quality.json', '-quality.log'):
                copy(root / (name + suffix), raw / kind / (name + suffix))
        history = root / 'commands.json'
        if history.exists():
            commands = [c for c in json.loads(history.read_text())
                        if c['name'].removesuffix('-quality') in configurations(kind)]
            (raw / kind / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    copy(Path('artifacts/offline-l40s/fused-math.json'), raw / 'offline/fused-math.json')
    copy(Path('artifacts/environment.json'), out / 'environment.json')
    recorded = Path('artifacts/source-sha256.json')
    sources = json.loads(recorded.read_text()) if recorded.exists() else {}
    hashes = {name: sources.get(name, hashlib.sha256(Path(name).read_bytes()).hexdigest())
              for name in MEASURED_SOURCES}
    (out / 'measured_source_sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
    for directory in ('eval', 'variable16k'):
        source = Path('data') / directory
        rows = [json.loads(line) for line in (source / 'manifest.jsonl').read_text().splitlines()]
        rows = [r for r in rows if r['sample_rate'] == 16000]
        target = raw / 'manifests' / directory
        target.mkdir(parents=True, exist_ok=True)
        (target / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        copy(source / 'provenance.json', target / 'provenance.json')
    print('Collected selected base/performant raw metadata')


if __name__ == '__main__':
    main()
