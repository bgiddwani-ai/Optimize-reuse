# Optimize RE-USE

Reproducible containerized inference for
[NVIDIA NemotronLabs RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE),
pinned to revision `31f82f2efad1095034492f236e8dac9239ba713b`.
Benchmarks cover **NVIDIA L40S 48 GB, mono 16 kHz clips, 1–10 seconds** and compare
only **base FP32** with the selected **performant BF16** path.

For offline jobs with varied lengths, use BF16 eager. On the same 24-clip job
(132.004 audio seconds), base took **7.958 s / 16.59 RTFx**, and performant took
**6.351 s / 20.79 RTFx**: **1.253× faster**. These times include setup, IO and WAV
export after Python imports; one job was measured per path.

For large buckets of repeated exact lengths, the performant path uses full-audio
CUDA graphs and cuDNN autotuning:

| Clip length | Base FP32 RTFx | Performant BF16 RTFx | Speedup | Performant batch |
|---|---:|---:|---:|---:|
| 1 second | 25.94 | 33.09 | 1.276× | 2 |
| 5 seconds | 30.87 | 46.99 | 1.522× | 1 |
| 10 seconds | 29.48 | 46.45 | 1.575× | 1 |

Medians of three trials, including the complete pipeline and transfers;
setup, file IO and capture are excluded. The one-second setting also uses a
fused bidirectional Triton join. Five/ten-second settings leave it disabled.
Base uses batch one. These are combined optimization gains, including batch
and precision changes. RTFx = input audio seconds / wall seconds; higher is faster.

![L40S base versus performant](reports/offline-l40s/performance.png)

Both paths retain FP32 STFT, normalization and synthesis. Paired output-SNR,
STOI and PESQ gates pass. See the [measured report](reports/offline-l40s/REPORT.md),
[Triton HTTP comparison](reports/offline-l40s/SERVING.md),
[raw evidence](reports/offline-l40s/raw) and [reproduction steps](docs/OFFLINE.md).

## Build and use

Requires Linux x86-64, a compatible NVIDIA driver, Docker and NVIDIA Container
Toolkit. The pinned image uses CUDA 12.8, PyTorch 25.03, TensorRT 10.9 and Triton
Server 25.03. Downloads retain the upstream license; weights are not stored here.

```bash
docker build -t reuse-opt:latest .
docker run --rm --gpus all --shm-size=2g \
  -v "$PWD:/workspace" -w /workspace reuse-opt:latest \
  python -m reuse_accel.download
```

Create a JSONL manifest with unique IDs and mono input paths relative to it:

```json
{"id":"clip-001","noisy":"noisy/001.wav","clean":"clean/001.wav"}
```

`clean` is optional for enhancement and required for paired perceptual scoring.
Run the performant varied-length job:

```bash
docker run --rm --gpus all --shm-size=2g \
  -v "$PWD:/workspace" -w /workspace reuse-opt:latest \
  python -m reuse_accel.offline --manifest data/jobs.jsonl \
    --sample-rate 16000 --precision bf16 --graph none --batch-size 1 \
    --warmup 0 --trials 1 --export-wav --output artifacts/offline-job
```

For a matched base run, use `--precision fp32` and a fresh output directory.
Outputs preserve each clip's sample count and rate. Exact sample counts are
grouped without temporal padding or chunking. Mostly unique lengths therefore
produce mostly batch-one buckets. Use graphs when repeated shapes amortize setup.

## Reproduce the benchmarks

From a fresh checkout on an idle L40S:

```bash
bash scripts/run_all.sh
```

This runs base versus performant for fixed shapes, varied lengths and Triton
HTTP, then checks signed quality deltas, audits waveform hashes and generates
reports. [Individual steps and timing definitions](docs/OFFLINE.md) describe the
recorded settings. TensorRT conversion remains available as an optional backend;
the selected performant path uses native BF16 Mamba/CNN execution.

## Validation and licenses

```bash
python -m unittest discover -s tests -v
python -m compileall -q reuse_accel scripts triton tests
git diff --check
sha256sum -c reports/offline-l40s/SHA256SUMS
```

CPU tests cover frontend/synthesis parity and exported CNN math. Throughput and
full-model quality qualification require the target GPU. The saved waveform
audit additionally needs the local input/output artifacts.

Original orchestration code: [MIT](LICENSE). Model/source: OpenMDW-1.1.
Evaluation fixture: LibriSpeech test-clean, CC BY 4.0. See [THIRD_PARTY.md](THIRD_PARTY.md).
