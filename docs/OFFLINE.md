# Offline CUDA graph experiment

**Status: qualified on NVIDIA L40S.** See the [measured report](../reports/offline-l40s/REPORT.md)
for 52 configurations, 928 passing paired checks, actual batch sizes, rejected
cases and timing scope. The earlier L4 reports remain separate.

The target workload is mono 16 kHz clips lasting 1–10 seconds. The initial
controlled matrix uses the existing 1, 5 and 10 second held-out clips. Run all
commands inside the provided CUDA container on an otherwise idle GPU.

## Process an offline manifest

```bash
docker run --rm --gpus all --shm-size=2g \
  -v "$PWD:/workspace" -w /workspace reuse-opt:latest \
  python -m reuse_accel.offline \
    --manifest data/eval/manifest.jsonl \
    --sample-rate 16000 --precision bf16 --graph none \
    --batch-size 1 --warmup 0 --trials 1 --export-wav \
    --output artifacts/offline-job
```

This is the recommended starting point for varied lengths. `--warmup 0` avoids
three discarded forwards for each unique shape and is supported for eager jobs.
The 24-distinct-length job measured 20.8 RTFx including setup/IO/export after
Python imports; forcing audio graphs measured 5.6 RTFx. Native execution has no
artificial batch-eight limit; available GPU memory sets the practical limit.

For large buckets of repeated exact shapes, use `--graph audio --warmup 3
--cudnn-benchmark`: batch two reached 32.92 RTFx at one second; batch one reached
46.99/46.45 RTFx at five/ten seconds. `--graph core` retains the earlier core-only
capture. The optional `--fused-bidirectional` Triton join reached 33.09 RTFx at one
second but regressed longer cases. It is not enabled by default. Kernel JIT,
autotuning and capture costs must be amortized across enough repeated shapes.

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
is verified by the saved paired model outputs in the L40S qualification.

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

## Reproduce the recorded offline qualification

Start with a fresh checkout and artifact directories. Build the Docker image as
documented in the main README, then run this sequence inside the container with
the checkout mounted at `/workspace` and `PYTHONPATH=/workspace`. The commands
run sequentially on one idle GPU. Result directories must be fresh so previous
evidence is preserved.

```bash
python -m reuse_accel.download
python scripts/inventory.py
python scripts/prepare_eval.py --speakers 4 --rates 8000 16000 48000
python scripts/offline_matrix.py --output artifacts/offline-l40s \
  --batch-sizes 1 2 4 8 16 32 --load-repeats 4 --trials 3
python -m reuse_accel.profile --graph none --output artifacts/profiles/eager
python -m reuse_accel.profile --graph audio --output artifacts/profiles/audio
python -m reuse_accel.build --precision bf16 --explicit-half --force-convolutions \
  --offline-16k --max-batch 2 --max-seconds 10 --output artifacts/engines/bf16-offline
python scripts/offline_controls.py
bash scripts/offline_serving.sh
python scripts/offline_fusion_controls.py
python scripts/offline_variable.py
python -m reuse_accel.profile --graph audio --cudnn-benchmark \
  --fused-bidirectional --output artifacts/profiles/fused
python scripts/verify_offline.py
python scripts/offline_report.py
python scripts/precision_audit.py --engines artifacts/engines/bf16-offline \
  --output reports/offline-l40s/engine_precision.json
python scripts/collect_offline.py
python scripts/plot_offline.py
```

The `offline-l40s` directory names identify the recorded experiment. The runners
execute on the available compatible NVIDIA GPU and save its actual hardware in
`environment.json`; rebuild engines for that GPU. The checked-in narrative is the
recorded L40S result. Fresh measurements generate CSV/JSON/plots for review.
The rejected batch-32 TensorRT attempt is retained in the original raw logs; the
reproduction sequence builds the useful batch-one/two profile directly.

Triton Server supports full-audio capture with `REUSE_CUDA_GRAPH=1` and
`REUSE_GRAPH_SCOPE=audio`. Use `REUSE_MAX_BATCH=1` for the recorded HTTP controls.
The custom GPU join is used by the standalone offline candidate, not these
server controls.

On the recorded toolkit 1.20.2 / driver 565.57.01 host, CDI generation required
the supported `disable-nvsandboxutils` feature flag after the sandbox utility
library crashed. If the same failure occurs, the tested repair is:

```bash
sudo nvidia-ctk cdi generate --feature-flag disable-nvsandboxutils \
  --output=/etc/cdi/nvidia.yaml
```
