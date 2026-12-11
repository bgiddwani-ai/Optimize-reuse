"""Audit the selected base/performant evidence, including saved waveform hashes."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark_config import ROOTS, configurations, selected


def digest(path):
    path = Path(path)
    if not path.exists() and str(path).startswith('/workspace/'):
        path = Path.cwd() / path.relative_to('/workspace')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    failures, records = [], []
    snapshot = Path('artifacts/upstream')
    provenance = json.loads((snapshot / 'snapshot.json').read_text())
    for name, info in provenance['files'].items():
        assert digest(snapshot / name) == info['sha256'], f'Upstream hash mismatch: {name}'
    inputs, outputs = {}, 0
    for kind, directory in ROOTS.items():
        root = Path('artifacts') / directory
        for name in configurations(kind):
            folder = root / name
            try:
                summary = json.loads((folder / 'summary.json').read_text())
                config = summary['configuration']
                predictions = [r for r in map(json.loads, (folder / 'requests.jsonl').read_text().splitlines())
                               if selected(kind, name, r)]
                trials = config.get('trials', config.get('repeat'))
                assert {r['trial'] for r in predictions} == set(range(trials)), 'Trial coverage'
                repeats = config.get('load_repeats', config.get('request_repeats', 1))
                counts = Counter((r['id'], r['trial']) for r in predictions)
                assert set(counts.values()) == {repeats}, 'Per-input repeat count'
                first = set()
                for row in predictions:
                    assert row['sample_rate'] == 16000, 'Only 16 kHz evidence is selected'
                    for key, sha_key in (('noisy', 'input_sha256'), ('clean', 'clean_sha256')):
                        if row.get(key):
                            if row[key] not in inputs:
                                inputs[row[key]] = digest(row[key])
                            assert inputs[row[key]] == row[sha_key], 'Input content hash'
                    if row['trial'] != 0 or row['output'] in first:
                        continue
                    first.add(row['output'])
                    audio = np.load(folder / row['output'])
                    assert audio.shape == (row['samples'],) and audio.dtype == np.float32, 'Output length/dtype'
                    assert np.isfinite(audio).all(), 'Nonfinite saved output'
                    assert hashlib.sha256(audio.tobytes()).hexdigest() == row['output_float32_sha256'], 'Output hash'
                    outputs += 1
                results = [r for r in summary['results'] if selected(kind, name, r)]
                assert all(np.isfinite(r['rtfx']) and r['rtfx'] > 0 for r in results), 'Invalid timing'
                quality = []
                if name != 'reference':
                    q = json.loads((root / (name + '-quality.json')).read_text())
                    assert q['passed'] and q['perceptual_evaluated'], 'Quality gate'
                    assert q['clean_reference_count'] == len(q['rows']), 'Clean reference coverage'
                    ids = {r['id'] for r in predictions}
                    quality = [r for r in q['rows'] if r['id'] in ids]
                    assert {r['id'] for r in quality} == ids and all(r['passed'] for r in quality), 'Quality IDs/gates'
                records.append({'kind': kind, 'configuration': name,
                                'measured_clips': len(predictions),
                                'measured_batches': sum(r['requests'] for r in results),
                                'saved_outputs': len(first), 'quality_checks': len(quality),
                                'measured_durations': sorted({r['duration'] for r in predictions}),
                                'trials': trials})
            except (AssertionError, OSError, ValueError, KeyError) as error:
                failures.append(f'{kind}/{name}: {error}')
    math = json.loads(Path('artifacts/offline-l40s/fused-math.json').read_text())
    assert math['passed'] and len(math['cases']) == 24
    result = {'passed': not failures, 'failures': failures, 'configurations': records,
              'configuration_count': len(records),
              'measured_clips': sum(c['measured_clips'] for c in records),
              'measured_batches': sum(c['measured_batches'] for c in records),
              'paired_quality_checks': sum(c['quality_checks'] for c in records),
              'saved_waveform_hashes_verified': outputs,
              'input_file_hashes_verified': len(inputs), 'upstream_hashes_verified': len(provenance['files']),
              'fused_math_checks': len(math['cases']),
              'quality_scope': 'Only selected base/performant durations; first output per unique input and configuration'}
    out = Path('reports/offline-l40s/acceptance.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'configurations'}, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
