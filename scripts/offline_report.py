"""Report the measured FP32 base versus selected BF16 performant paths only."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from benchmark_config import FIXED, SERVING, VARIABLE, selected


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def quality_summary(rows):
    assert rows and all(r['passed'] for r in rows)
    return {'clips': len(rows),
            **{'mean_' + key: mean(r[key] for r in rows)
               for key in ('delta_pesq', 'delta_stoi', 'delta_si_sdr_db')},
            'minimum_output_snr_db': min(r['output_snr_db'] for r in rows),
            'worst_delta_pesq': min(r['delta_pesq'] for r in rows),
            'worst_delta_stoi': min(r['delta_stoi'] for r in rows)}


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--artifacts', default='artifacts')
    p.add_argument('--output', default='reports/offline-l40s')
    args = p.parse_args()
    artifacts, out = Path(args.artifacts), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows, quality_rows = [], []
    fixed = artifacts / 'offline-l40s'
    for name in FIXED:
        summary = load(fixed / name / 'summary.json')
        cfg = summary['configuration']
        assert summary['gpu'] == 'NVIDIA L40S', 'This recorded comparison targets L40S'
        results = [r for r in summary['results'] if selected('offline', name, r)]
        if name != 'reference':
            q = load(fixed / (name + '-quality.json'))
            assert q['passed'] and q['perceptual_evaluated']
            ids = {r['id'] for r in map(json.loads, (fixed / name / 'requests.jsonl').read_text().splitlines())
                   if selected('offline', name, r)}
            quality_rows += [r for r in q['rows'] if r['id'] in ids]
        for seconds in FIXED[name]:
            trials = [r for r in results if r['samples'] == seconds * 16000]
            assert len(trials) == 3 and {r['trial'] for r in trials} == {0, 1, 2}
            assert cfg['backend'] == 'torch' and cfg['precision'] == ('fp32' if name == 'reference' else 'bf16')
            rows.append({'path': 'base' if name == 'reference' else 'performant',
                         'configuration': name, 'seconds': seconds, 'sample_rate': 16000,
                         'precision': cfg['precision'], 'graph': cfg['graph'],
                         'batch_size': cfg['batch_size'],
                         'cudnn_benchmark': cfg.get('cudnn_benchmark', False),
                         'fused_bidirectional': cfg.get('fused_bidirectional', False),
                         'trials': 3, 'median_rtfx': median(r['rtfx'] for r in trials),
                         'minimum_rtfx': min(r['rtfx'] for r in trials),
                         'maximum_rtfx': max(r['rtfx'] for r in trials)})
    for row in rows:
        base = next(r for r in rows if r['path'] == 'base' and r['seconds'] == row['seconds'])
        row['speedup_vs_base'] = row['median_rtfx'] / base['median_rtfx']
    rows.sort(key=lambda r: (r['seconds'], r['path']))
    summary = {'gpu': 'NVIDIA L40S', 'comparison': 'Strict FP32 base versus selected BF16 performant policy',
               'timing_scope': 'Preloaded pinned H2D + complete enhancement + pinned D2H, queued on one stream with final synchronization',
               'excluded': 'file IO, setup, warmup, graph capture, validation and exports',
               'rows': rows}
    save(out / 'summary.json', summary)
    with (out / 'performance.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    fixed_quality = quality_summary(quality_rows)
    save(out / 'selection.json', {'fixed_shapes': [r for r in rows if r['path'] == 'performant'],
                                'selected_quality': fixed_quality,
                                'variable_length_recommendation': {'precision': 'bf16', 'backend': 'torch',
                                    'graph': 'none', 'batch_size': 1, 'warmup': 0, 'trials': 1}})
    jobs = []
    for name in VARIABLE:
        s = load(artifacts / 'variable-l40s' / name / 'summary.json')
        seconds = sum(r['audio_seconds'] for r in s['results'])
        wall = s['job_seconds_including_setup_and_export']
        jobs.append({'path': 'base' if name == 'reference' else 'performant',
                     'configuration': name, 'audio_seconds': seconds,
                     'job_seconds_after_imports': wall, 'job_rtfx': seconds / wall})
    for job in jobs:
        job['speedup_vs_base'] = job['job_rtfx'] / jobs[0]['job_rtfx']
    save(out / 'variable_jobs.json', jobs)
    variable_quality = quality_summary(load(artifacts / 'variable-l40s/bf16-eager-quality.json')['rows'])
    save(out / 'quality.json', {'direction': 'performant minus strict FP32 base',
                              'gates': {'minimum_output_snr_db': 20, 'minimum_delta_pesq': -.05,
                                        'minimum_delta_stoi': -.01},
                              'fixed': fixed_quality, 'variable': variable_quality})
    serving = []
    for name in SERVING:
        s = load(artifacts / 'serving-l40s' / name / 'summary.json')
        q = load(artifacts / 'serving-l40s' / (name + '-quality.json'))
        assert q['passed'] and len(s['results']) == 3
        parts = name.split('-')
        serving.append({'path': 'base' if name.startswith('fp32-') else 'performant',
                        'configuration': name, 'seconds': int(parts[-2][1:]),
                        'concurrency': int(parts[-1][1:]),
                        'median_rtfx': median(r['rtfx'] for r in s['results']),
                        'median_p50_ms': median(r['p50_ms'] for r in s['results']),
                        'median_p99_ms': median(r['p99_ms'] for r in s['results'])})
    save(out / 'serving.json', serving)
    table = ['| Clip | Concurrency | Base RTFx | Performant RTFx | Speedup | Base / performant p50 ms |',
             '|---:|---:|---:|---:|---:|---:|']
    for seconds in (1, 5):
        for concurrency in (1, 32):
            b, c = [next(r for r in serving if r['path'] == mode and r['seconds'] == seconds
                         and r['concurrency'] == concurrency) for mode in ('base', 'performant')]
            table.append(f"| {seconds} s | {concurrency} | {b['median_rtfx']:.3f} | {c['median_rtfx']:.3f} | "
                         f"{c['median_rtfx']/b['median_rtfx']:.3f}x | {b['median_p50_ms']:.2f} / {c['median_p50_ms']:.2f} |")
    (out / 'SERVING.md').write_text('# L40S Triton HTTP: base versus performant\n\n'
        'Base: native FP32 eager. Performant: native BF16 with full-audio CUDA graphs. '
        'Both use batch-one dispatch, without cuDNN autotuning or the fused join. '
        'These are serving settings, separate from the offline policy.\n\n'
        'Each point is the median of three trials with 64 requests per trial. '
        'Latency includes HTTP serialization, queueing, inference and response. '
        'Both concurrency levels execute actual batches of one. All eight points pass paired quality gates.\n\n'
        + '\n'.join(table) + '\n\nSee [raw serving records](raw/serving) for each trial, p99, '
        'request hashes, output hashes and Triton execution statistics.\n')
    fixed_table = ['| Clip | Base FP32 RTFx | Performant BF16 RTFx | Speedup | Performant batch |',
                   '|---:|---:|---:|---:|---:|']
    for seconds in (1, 5, 10):
        b, c = [next(r for r in rows if r['path'] == mode and r['seconds'] == seconds)
                for mode in ('base', 'performant')]
        fixed_table.append(f"| {seconds} s | {b['median_rtfx']:.2f} | {c['median_rtfx']:.2f} | {c['speedup_vs_base']:.3f}x | {c['batch_size']} |")
    job_table = ['| Path | Job seconds | Job RTFx | Speedup |', '|---|---:|---:|---:|']
    for r in jobs:
        job_table.append(f"| {r['path'].capitalize()} | {r['job_seconds_after_imports']:.3f} | {r['job_rtfx']:.2f} | {r['speedup_vs_base']:.3f}x |")
    acceptance = load(out / 'acceptance.json')
    assert acceptance['passed']
    report = f'''# RE-USE on NVIDIA L40S: base versus performant

Measured on one L40S 48 GB GPU at a 350 W power limit. Pinned model revision:
`31f82f2efad1095034492f236e8dac9239ba713b`. The [environment](environment.json)
records the software and hardware. The container pins PyTorch 25.03, TensorRT
10.9 and Triton Server 25.03. Only 16 kHz mono clips are benchmarked here.

## Varied-length offline job

Use BF16 eager for short jobs with mostly unique lengths. Both paths use batch
one, zero warmup, one pass and FLOAT WAV exports. The same 24 distinct lengths
span 1–10 seconds and total {jobs[0]['audio_seconds']:.3f} audio seconds.

{chr(10).join(job_table)}

![Varied-length job comparison](variable_jobs.png)

Timing starts after Python imports and includes model setup, input validation,
file IO, pinning, inference and exports. Final metadata writing and interpreter
startup are excluded. This is one measured job per path; no repeated-job variance
is claimed. It is a separate timing scope from the table below.

## Repeated exact-length buckets

{chr(10).join(fixed_table)}

![Fixed-length comparison](performance.png)

Medians of three trials. Each duration has eight unique clips repeated four times
per trial to measure load throughput. RTFx is total input audio seconds divided
by wall seconds; higher is faster. Timing includes pinned H2D, complete
enhancement, pinned D2H, host scheduling and final synchronization. Model loading,
file IO, warmup, capture and exports are excluded.

Base uses strict FP32 eager, batch one and TF32 disabled. Performant uses BF16,
FP32 STFT/normalization/synthesis, full-audio CUDA graphs and cuDNN autotuning.
One-second buckets use batch two and the fused bidirectional Triton join;
five/ten-second buckets use batch one without that join. The speedup combines
precision, batching, autotuning, fusion and capture changes; it does not isolate
CUDA graphs. Capture/setup costs must be amortized by repeated exact shapes.

Exact sample counts are grouped without padding or chunking. Padding changes
InstanceNorm statistics. A single active graph bounds cache memory; each new
shape requires warmup and capture. These fixed-length rates do not describe
arbitrary varied-length jobs.

## Signed quality deltas

Deltas are performant minus base, paired on identical input and clean-reference
hashes. Fixed policy: {fixed_quality['clips']} unique paired clips. Varied job:
{variable_quality['clips']} crops from the same eight ten-second source pairs;
these do not add independent speakers or noise conditions.

| Workload | Mean PESQ delta | Mean STOI delta | Minimum output SNR dB |
|---|---:|---:|---:|
| Fixed policy | {fixed_quality['mean_delta_pesq']:+.6f} | {fixed_quality['mean_delta_stoi']:+.8f} | {fixed_quality['minimum_output_snr_db']:.2f} |
| Varied job | {variable_quality['mean_delta_pesq']:+.6f} | {variable_quality['mean_delta_stoi']:+.8f} | {variable_quality['minimum_output_snr_db']:.2f} |

Every selected pair passes output SNR ≥20 dB, PESQ delta ≥−0.05 and STOI delta
≥−0.01. SI-SDR deltas and worst-case values are in [quality.json](quality.json).
The fixture uses four LibriSpeech test-clean speakers with seeded AWGN at 0/10 dB;
results do not establish multilingual or real-noise quality.

## Evidence and reproduction

[Reproduction steps](../../docs/OFFLINE.md) run only base and performant paths.
[Triton HTTP comparison](SERVING.md) uses the same two labels with its recorded
serving settings. [CSV](performance.csv), [summary](summary.json),
[raw records](raw), [source hashes](measured_source_sha256.json) and
[acceptance audit](acceptance.json) accompany the plots.

The selected scope contains {acceptance['measured_clips']:,} measured clip responses,
{acceptance['paired_quality_checks']} paired quality checks and
{acceptance['saved_waveform_hashes_verified']} verified saved waveform hashes.
The two fixed-policy processes originally measured all three durations; their
raw files remain byte-for-byte intact, while tables and the audit select only
the policy's assigned durations. Other tested settings are excluded.
Large audio arrays, downloaded data and weights remain in ignored local artifacts.
`SHA256SUMS` verifies the published metadata; the waveform audit additionally
requires the saved arrays and inputs. No GPU measurements were rerun when
simplifying this report.
'''
    (out / 'REPORT.md').write_text(report)
    print(json.dumps({'fixed_rows': len(rows), 'variable_paths': len(jobs), 'serving_points': len(serving)}))


if __name__ == '__main__':
    main()
