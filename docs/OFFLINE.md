# Reproduce L40S base versus performant

The [recorded results](../reports/offline-l40s/REPORT.md) cover mono 16 kHz clips,
1–10 seconds, on one otherwise idle NVIDIA L40S. Use a fresh checkout and empty
artifact directories. The workflow refuses to overwrite previous measurements.

## 1. Build and prepare

```bash
docker build -t reuse-opt:latest .
docker run --rm --gpus all --shm-size=2g \
  -v "$PWD:/workspace" -w /workspace -it reuse-opt:latest bash
```

Run the remaining commands inside that container:

```bash
python -m reuse_accel.download
python scripts/inventory.py
python scripts/prepare_eval.py --speakers 4 --rates 8000 16000 48000
```

The model revision and upstream file hashes are pinned. The fixture records the
LibriSpeech test-clean archive hash, four speakers, seed 20261210, and AWGN at
0/10 dB. Preserve the listed fixture-rate order to reproduce the RNG sequence
and exact input hashes. **Only its 24 clips at 16 kHz are benchmarked**; other
fixture rates do not enter any result. The data are English with synthetic noise.

## 2. Fixed lengths: base versus performant

```bash
python scripts/offline_matrix.py
python scripts/fused_check.py --output artifacts/offline-l40s/fused-math.json
```

The runner launches a fresh process for base and each performant policy setting,
then checks paired waveform, SI-SDR, STOI and PESQ deltas against strict FP32:

| Setting | Base | Performant |
|---|---|---|
| Backend | Native PyTorch | Native PyTorch |
| Precision | FP32, TF32 disabled | BF16, FP32 normalization/frontend/synthesis |
| Graph | None | Full audio pipeline |
| cuDNN autotuning | Disabled | Enabled |
| Actual batch, 1 second | 1 | 2 |
| Actual batch, 5 / 10 seconds | 1 | 1 |
| Fused Triton join | Disabled | Enabled only for 1 second |
| Trials / warmups | 3 / 3 | 3 / 3 |
| Load repeats | 4 | 4 |

There are eight unique clips per duration, repeated four times per trial. Load
repeats increase measured work, not independent quality samples. To retain the
recorded process/warmup order, each performant process measures all three
buckets; reporting uses only its assigned durations. The raw records remain
unchanged. The comparison contains six rows: base and performant at each length.

For a large production bucket of one-second clips, use:

```bash
python -m reuse_accel.offline --manifest data/jobs.jsonl --sample-rate 16000 \
  --seconds 1 --precision bf16 --graph audio --batch-size 2 \
  --cudnn-benchmark --fused-bidirectional --warmup 3 --trials 1 \
  --export-wav --output artifacts/one-second-job
```

For five/ten-second buckets use `--batch-size 1`, omit `--fused-bidirectional`,
and set the appropriate `--seconds`. The benchmark runner omits WAV exports
and uses three trials with four load repeats, as recorded in the table above.

Fixed-shape wall time includes preloaded pinned H2D, complete enhancement,
pinned D2H, host scheduling and final CUDA synchronization. Setup, file IO,
pinning, warmup, capture, validation and exports are excluded. The full graph
captures STFT, model inference, artifact suppression and synthesis. It uses
inverse FFT and overlap-add with a window envelope validated before capture.

Only one active graph is cached. Every new shape needs warmup/capture. Graph
outputs reuse their buffer; the runner queues D2H before replaying the next batch
on the same stream. Exact-shape grouping avoids padding, which would change
InstanceNorm statistics. These rates apply when capture costs are amortized.

## 3. Varied lengths: base versus performant

```bash
python scripts/offline_variable.py
```

This makes the recorded 24 distinct lengths spanning 1–10 seconds by cropping
the eight existing ten-second input pairs. Both paths use eager batch one,
zero warmup, one pass and FLOAT WAV export. Base is FP32; performant is BF16.
No graphs, autotuning or fused join are enabled for this workload. Use the same
settings for arbitrary varied-length jobs as shown in the main README.

The job timer starts after Python imports and includes model setup, input IO,
validation, pinning, inference and exports. Final metadata writing and interpreter
startup are excluded. One job was recorded per path, separately from the
three-trial fixed-shape metric. Crops reuse the source speakers/noise conditions.

## 4. Triton HTTP: base versus performant

```bash
bash scripts/offline_serving.sh
```

This starts one server at a time: base FP32 eager, then performant BF16 with
full-audio CUDA graphs. Both use batch-one dispatch, without cuDNN autotuning or
fusion. Each serves one/five-second clips at concurrency 1/32, 64 requests per
trial, three trials. Queue-inclusive latency and aggregate RTFx appear in
[SERVING.md](../reports/offline-l40s/SERVING.md). Concurrency is not execution batch.
The script shuts down its own server on completion or failure.

To run the performant server independently:

```bash
REUSE_BACKEND=torch REUSE_PRECISION=bf16 REUSE_MAX_BATCH=1 \
  REUSE_CUDA_GRAPH=1 REUSE_GRAPH_SCOPE=audio bash scripts/serve.sh
```

Use `REUSE_PRECISION=fp32 REUSE_CUDA_GRAPH=0` for base. The serving commands are
for repeated shapes; varied traffic must amortize any recaptures. From a client
with the client dependencies installed:

```bash
python -m reuse_accel.enhance noisy.wav enhanced.wav --url localhost:8000
```

## 5. Audit and generate reports

```bash
python scripts/verify_offline.py
python scripts/collect_offline.py
python scripts/offline_report.py
python scripts/plot_offline.py
python scripts/checksums.py
sha256sum -c reports/offline-l40s/SHA256SUMS
```

Per-clip gates are output SNR ≥20 dB, STOI delta ≥−0.01 and PESQ delta ≥−0.05,
with signed performant-minus-base deltas. SI-SDR is informational. The audit
checks trial/repeat coverage, input and saved output hashes, finite float32
audio with unchanged lengths, upstream files and fused-join math. It selects
only the fixed policy's assigned durations, plus the two varied-job paths and
two HTTP paths. Raw metadata and plots are generated from existing measurements;
large arrays, input audio and weights stay outside Git.

## Optional TensorRT backend

TensorRT conversion is available for the CNN encoder and magnitude/phase
decoders; Mamba keeps its native CUDA kernels and STFT/iSTFT stay FP32. This
backend is separate from the selected performant comparison above. Build on
the target GPU, rather than copying engine plans between GPUs:

```bash
python -m reuse_accel.build --precision bf16 --offline-16k --max-batch 2 \
  --explicit-half --force-convolutions --output artifacts/engines/bf16-offline
python scripts/precision_audit.py --engines artifacts/engines/bf16-offline \
  --output artifacts/engines/bf16-offline/precision.json
```

For hybrid inference, add `--backend hybrid --engines artifacts/engines/bf16-offline`
to the offline runner. Inspect actual engine formats and repeat the paired
quality check before using another backend. No TensorRT performance rows are
included in this base/performant report.
