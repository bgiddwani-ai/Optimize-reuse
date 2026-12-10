# Optimize RE-USE

Containerized acceleration candidates and matched benchmarks for
[NVIDIA NemotronLabs RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE),
pinned to revision `31f82f2efad1095034492f236e8dac9239ba713b`.

The candidate uses **TensorRT for the convolutional encoder and magnitude/phase
decoders**, the original **Mamba CUDA kernels** for bidirectional time/frequency
modeling, and **FP32 STFT/iSTFT**. FP16/BF16 enable mixed precision; inspect the
saved engine layer reports for the selected TensorRT tactics. This is a hybrid
implementation, not a claim that selective scan has been converted to TensorRT.
Optional CUDA graphs reduce host launch overhead for exact repeated shapes.

Current validation and measured results are recorded in `reports/`. Do not infer
a speedup or quality pass from the presence of build/benchmark code.

On the recorded evaluation, **eager FP16 autocast produced nonfinite output and
was rejected**. Eager BF16 passed all 72 paired checks. BF16 is the serving
default; TensorRT and serving qualification status are recorded separately.

## Requirements

Linux x86-64, an NVIDIA GPU supporting the requested precision, a compatible
NVIDIA driver, Docker, NVIDIA Container Toolkit, and sufficient disk space for
the NVIDIA images and build cache. Baseline images use CUDA 12.8 and TensorRT
10.9; consult their driver compatibility requirements. Build engines on the
target GPU. The reference model requires a CUDA device.

## Reproduce the full experiment

```bash
bash scripts/run_all.sh
```

This builds the container, downloads the pinned model, prepares 72 paired clips,
runs three local trials across precisions and TensorRT activation modes, selects
the fastest quality-passing eager TensorRT candidate, and compares Triton FP32,
eager BF16, and hybrid BF16 at concurrency 1/4/8/16/32. Each serving point uses
64 requests per trial and three trials. Raw results stay in `artifacts/results`;
tables and plots are written to `reports`. The commands below run individual steps.

## Build and download

```bash
docker build -t reuse-opt:latest .
mkdir -p artifacts data
docker run --rm --gpus all --shm-size=2g \
  -v "$PWD:/workspace" -w /workspace reuse-opt:latest \
  python -m reuse_accel.download
docker run --rm --gpus all --shm-size=2g \
  -v "$PWD:/workspace" -w /workspace reuse-opt:latest \
  python scripts/inventory.py
```

Weights and upstream source are downloaded into `artifacts/upstream`, retaining
their license. They are not redistributed in this Git repository. The download
manifest records the exact source revision, sizes, and SHA256 hashes; upstream
LFS hashes are verified.

## Evaluation data

Provide a JSONL manifest with unique IDs and mono input paths. Paths are relative
to the manifest. Optional clean audio must have the same rate and sample count.

```json
{"id":"sample-001","noisy":"noisy/001.wav","clean":"clean/001.wav"}
```

Alternatively, create a deterministic held-out English speech check:

```bash
docker run --rm --gpus all -v "$PWD:/workspace" reuse-opt:latest \
  python scripts/prepare_eval.py --speakers 8
```

This uses separate LibriSpeech test-clean speakers and seeded additive white
Gaussian noise. It downloads the original OpenSLR archive and records its hash.
The source recordings are 16 kHz; the 8/48 kHz cases use deterministic resampling.
Native full-band 48 kHz fidelity requires a separate native-rate evaluation.
It is not an URGENT, multilingual, clipping, packet-loss, or reverberation
evaluation. Use a representative paired dataset for those claims.

## Local reference, conversion, and comparison

```bash
docker run --rm --gpus all --shm-size=2g -v "$PWD:/workspace" reuse-opt:latest \
  bash scripts/local_matrix.sh data/eval/manifest.jsonl
```

The matrix contains eager FP32, eager FP16/BF16, hybrid FP16/BF16, and hybrid with
CUDA graphs. All backends use the same input IDs and source hashes. Requests are
grouped by exact rate and length without time padding. Build profiles cover
approximately 0.5–10 seconds at the seven model-supported sample rates at batch
one. A separate profile allows batches up to eight at up to 16 kHz / 5 seconds.
The server splits larger scheduled batches when the selected profile requires it.
Longer audio needs separately evaluated chunking or larger
profiles; this repository does not silently change long-audio semantics.

`scripts/qualify_explicit_bf16.sh` adds explicit BF16 convolution activations while
keeping normalization statistics and affine parameters in FP32.
`python -m reuse_accel.select` records the measured candidate selection and
engine hashes. FP16 modes that produce nonfinite output are rejected before
conversion rather than included in speed comparisons.

`benchmark.py` accepts `--batch-size 1`, `4`, or `8` for a batch sweep. Three
trials are run by default. Timed steady-state local inference includes H2D,
STFT, model, output suppression, iSTFT, and D2H. File reads/writes, initialization,
engine build, warmup, and graph capture are excluded and identified as such.
`core_rtfx` measures the model region using CUDA events and is a different metric.

RTFx is **total input audio seconds / measured elapsed seconds**; higher is
faster. Compare like-for-like rate, length, batch size, and timing scope. Do not
present a concurrency gain as a single-request latency gain.

## Triton serving

```bash
docker run --rm --gpus all --shm-size=2g --name reuse-server \
  -p 127.0.0.1:8000:8000 -p 127.0.0.1:8001:8001 -p 127.0.0.1:8002:8002 \
  -v "$PWD:/workspace" -e REUSE_PRECISION=bf16 \
  -e REUSE_BACKEND=hybrid -e REUSE_ENGINES=/workspace/artifacts/engines/bf16 \
  -e REUSE_CUDA_GRAPH=0 reuse-opt:latest bash scripts/serve.sh
```

The Python backend orchestrates TensorRT and native CUDA in one GPU process.
Compatible exact-length requests can batch to eight with a 1 ms queue delay.
Different sample rates are partitioned inside `execute`. Outputs retain each
input's sample rate and sample count. `REUSE_CUDA_GRAPH=1` enables a bounded
single-shape graph cache; varied batch shapes may recapture and increase latency.
Benchmark both settings under the actual traffic mix before enabling it.

```bash
for c in 1 4 8 16 32; do
  docker run --rm --network host -v "$PWD:/workspace" reuse-opt:latest \
    python -m reuse_accel.client_benchmark --manifest data/eval/manifest.jsonl \
    --concurrency "$c" --backend hybrid --precision bf16 \
    --output "artifacts/results/triton-bf16-c$c"
done
```

The HTTP client reports queue-inclusive p50/p95/p99 latency and aggregate RTFx.
Before/after Triton statistics retain inference/execution counts and batch
histograms. Record achieved execution batch sizes separately from concurrency.
Use a separate eager-FP32 server run (`REUSE_BACKEND=torch`,
`REUSE_PRECISION=fp32`) for matched serving comparisons.

Enhance one mono file through the server:

```bash
python -m reuse_accel.enhance noisy.wav enhanced.wav --url localhost:8000
```

Omit `--url` inside the GPU container to run the selected local TensorRT candidate.
The WAV client preserves sample rate and sample count and saves float32 output.

## Delta gates

```bash
python -m reuse_accel.quality --reference artifacts/results/reference \
  --candidate artifacts/results/hybrid-bf16-eager --perceptual \
  --output artifacts/results/quality-bf16.json
```

The scorer checks complete matching IDs/input hashes and finite, length-matched
outputs. It records waveform RMSE, relative RMSE, maximum absolute error, and SNR
relative to eager FP32. With clean references it adds SI-SDR and, when requested,
STOI/PESQ with signed **candidate-minus-FP32** deltas. PESQ/STOI are evaluated
consistently at 16 kHz. No ASR WER claim is made by an audio-enhancement delta.

Default provisional per-clip gates are output SNR >=20 dB, STOI delta >=-0.01,
and PESQ delta >=-0.05. These are configurable engineering checks rather than
user-approved production thresholds. Never deploy a candidate solely because
it is faster. Silent/invalid inputs and missing references need explicit review.

## Validation

```bash
python -m unittest discover -s tests -v
python -m compileall -q reuse_accel scripts triton tests
git diff --check
```

CPU tests compare the exported subgraph math and frontend against the pinned
upstream source at all seven supported sample rates. GPU engine parity,
end-to-end quality, and measured throughput require the actual target GPU.

## Licenses and sources

Original orchestration code: MIT (`LICENSE`). Model weights and downloaded source:
[OpenMDW-1.1](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE/blob/main/LICENSE).
Mamba and causal-conv1d retain their own upstream licenses in the installed
packages. LibriSpeech data are CC BY 4.0; retain dataset attribution.

See `THIRD_PARTY.md` for source and runtime references.
