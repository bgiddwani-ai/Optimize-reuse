# Offline CUDA graph experiment

**Status: implemented, CPU math checks pass; GPU capture, throughput and complete
model quality qualification are pending.** No performance gain is claimed for
this path yet. The existing reports describe the earlier experiment.

The target workload is mono 16 kHz clips lasting 1–10 seconds. The initial
controlled matrix uses the existing 1, 5 and 10 second held-out clips. Run all
commands inside the provided CUDA container on an otherwise idle GPU.

## Process an offline manifest

```bash
docker run --rm --gpus all --shm-size=2g \
  -v "$PWD:/workspace" -w /workspace reuse-opt:latest \
  python -m reuse_accel.offline \
    --manifest data/eval/manifest.jsonl \
    --sample-rate 16000 --precision bf16 --graph audio \
    --batch-size 1 --trials 1 --export-wav \
    --output artifacts/offline-job
```

This command is an experimental candidate invocation, not a recommendation of
the best batch size. Select the batch size and graph mode from matched GPU
measurements. Replace `--graph audio` with `none` for the eager control or `core`
for the existing model-only graph. Native execution has no artificial batch-eight
limit in this runner; available GPU memory sets the practical limit.

The manifest format is documented in the main README. File names are derived
from a hash of each input ID and prefixed with the actual batch size. The
`requests.jsonl` file maps input IDs to output arrays; `--export-wav` additionally
exports FLOAT WAV files alongside those arrays. The default rate filter selects
16 kHz input and never resamples it. No duration filter is applied unless
`--seconds` is supplied.

Clips are grouped by exact sample count and rate. Each input is processed once
per trial by default. There is no length padding or chunking: temporal padding
changes the model's InstanceNorm statistics. Production workloads with mostly
unique lengths may therefore have mostly batch-one buckets.

## Run the controlled matrix

```bash
docker run --rm --gpus all --shm-size=2g \
  -v "$PWD:/workspace" -w /workspace reuse-opt:latest \
  python scripts/offline_matrix.py \
    --manifest data/eval/manifest.jsonl \
    --batch-sizes 1 2 4 8 16 32 \
    --load-repeats 4 --trials 3 \
    --engines artifacts/engines/bf16-strict \
    --output artifacts/offline-matrix
```

Each candidate runs in a fresh process to isolate OOM failures and graph memory.
The matrix compares eager FP32 with native BF16 eager, core graph, and full audio
graph at each requested batch size. The optional TensorRT directory adds hybrid
BF16 controls at batch one, where existing profiles support all three durations.
Larger TensorRT batches need appropriate rebuilt profiles before comparison.

`--load-repeats 4` explicitly repeats the eight existing unique clips in each
duration bucket four times, permitting an actual batch of 32. Repeated clips
measure load throughput and do not increase the quality evaluation set. Reports
record unique utterances, load utterances, requested batch size and actual batch
size separately. Partial batches are measured as their actual size.

Successful candidates receive paired signed SI-SDR, STOI, PESQ and waveform
checks against the same run's eager FP32 reference. Gates are unchanged from the
existing qualification: output SNR ≥20 dB, STOI delta ≥−0.01 and PESQ delta ≥−0.05.
Failures and process logs remain in `matrix.json` and per-candidate log files.
A completed sweep can contain rejected candidates; inspect individual quality
results before selecting a configuration. No deployment is performed.

## Timing and capture

Steady-state wall time includes pinned H2D, the complete enhancement pipeline,
pinned D2H, host scheduling and a final CUDA synchronization. Requests within an
exact-shape bucket queue on one stream. Model loading, input file IO, pinning,
warmup, capture, output validation and exports are excluded. Setup and exports
are also included in a separate total job duration; it is not a replacement for
a production file-IO benchmark. Three trials are the default.

The full audio graph captures STFT, model inference, artifact suppression and
synthesis. `torch.istft` performs a host-visible window-envelope check; the new
synthesis uses inverse FFT and overlap-add with a window envelope validated
before capture. FP32 synthesis is preserved. CPU tests compare it to the pinned
model's current synthesis at every supported rate, with exact and odd sample
counts, multiple batch sizes and suppressed frames. Full-model GPU comparison
is still required.

One active graph is retained, bounding graph cache growth. Every new exact shape
requires warmup and capture. `audio_graph_capture_seconds` records full-audio
capture/setup time; short jobs can lose any steady-state benefit to this cost.
The returned CUDA graph output buffer is reused, so callers must consume or
copy it before the next invocation. The provided runner queues its D2H copy
before replaying the next batch on the same stream.

## Profile the bottleneck

```bash
python -m reuse_accel.profile --seconds 1 --batch-size 1 \
  --precision bf16 --graph none --output artifacts/profile-eager
python -m reuse_accel.profile --seconds 1 --batch-size 1 \
  --precision bf16 --graph audio --output artifacts/profile-audio-graph
```

The profiler writes a Chrome trace and CPU/CUDA operator tables. These runs are
diagnostic and must not be used as benchmark timings. Inspect kernel costs and
host launch gaps before attempting further kernel changes.
