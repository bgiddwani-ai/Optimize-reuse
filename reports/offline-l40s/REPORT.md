# RE-USE on NVIDIA L40S: base versus performant

Measured on one L40S 48 GB GPU at a 350 W power limit. Pinned model revision:
`31f82f2efad1095034492f236e8dac9239ba713b`. The [environment](environment.json)
records the software and hardware. The container pins PyTorch 25.03, TensorRT
10.9 and Triton Server 25.03. Only 16 kHz mono clips are benchmarked here.

## Varied-length offline job

Use BF16 eager for short jobs with mostly unique lengths. Both paths use batch
one, zero warmup, one pass and FLOAT WAV exports. The same 24 distinct lengths
span 1–10 seconds and total 132.004 audio seconds.

| Path | Job seconds | Job RTFx | Speedup |
|---|---:|---:|---:|
| Base | 7.958 | 16.59 | 1.000x |
| Performant | 6.351 | 20.79 | 1.253x |

![Varied-length job comparison](variable_jobs.png)

Timing starts after Python imports and includes model setup, input validation,
file IO, pinning, inference and exports. Final metadata writing and interpreter
startup are excluded. This is one measured job per path; no repeated-job variance
is claimed. It is a separate timing scope from the table below.

## Repeated exact-length buckets

| Clip | Base FP32 RTFx | Performant BF16 RTFx | Speedup | Performant batch |
|---:|---:|---:|---:|---:|
| 1 s | 25.94 | 33.09 | 1.276x | 2 |
| 5 s | 30.87 | 46.99 | 1.522x | 1 |
| 10 s | 29.48 | 46.45 | 1.575x | 1 |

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
hashes. Fixed policy: 24 unique paired clips. Varied job:
24 crops from the same eight ten-second source pairs;
these do not add independent speakers or noise conditions.

| Workload | Mean PESQ delta | Mean STOI delta | Minimum output SNR dB |
|---|---:|---:|---:|
| Fixed policy | +0.000226 | +0.00000321 | 43.47 |
| Varied job | +0.001274 | -0.00000994 | 44.98 |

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

The selected scope contains 2,160 measured clip responses,
112 paired quality checks and
160 verified saved waveform hashes.
The two fixed-policy processes originally measured all three durations; their
raw files remain byte-for-byte intact, while tables and the audit select only
the policy's assigned durations. Other tested settings are excluded.
Large audio arrays, downloaded data and weights remain in ignored local artifacts.
`SHA256SUMS` verifies the published metadata; the waveform audit additionally
requires the saved arrays and inputs. No GPU measurements were rerun when
simplifying this report.
