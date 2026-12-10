# Recorded qualification

All 26 configurations passed the completeness audit. Seven local configurations
cover 8/16/48 kHz × 1/5/10 seconds, batch one, with three trials and eight clips
per shape. Nineteen Triton load points use eight unique 16 kHz, five-second clips,
repeated to 64 requests per trial for three trials. This totals **5,160 measured
requests**. Warmup, engine build and graph capture are excluded from those counts.

The 25 quality comparisons contain **584 paired checks, zero failed clips**.
Each saved unique serving output is scored once per configuration; all 3,648
measured load responses are checked for finite values and matching length.
These are bounded closed-loop experiments, rather than production capacity tests.

Hardware: one NVIDIA L4 (23,034 MiB), four host vCPUs, 72 W GPU power limit,
driver 595.112.07. GPU work ran inside the pinned Docker runtime: PyTorch
2.7.0a0+7c8ec84dab.nv25.03, CUDA 12.8, TensorRT 10.9.0.34, Triton 25.03.
Full software and memory inventory is in `environment.json`.

## Latency and throughput

Local timing includes H2D, STFT, inference, suppression, iSTFT and D2H; disk IO
is excluded. Local 16 kHz, five-second results:

| Local backend | RTFx | p50 ms | Speedup vs strict FP32 |
|---|---:|---:|---:|
| hybrid-bf16-explicit-eager | 10.804 | 462.609 | 1.284x |
| hybrid-bf16-strict-eager | 11.226 | 445.152 | 1.334x |
| reference | 8.416 | 596.242 | 1.000x |
| torch-bf16 | 11.447 | 436.765 | 1.360x |

Triton uses buffered audio over same-host loopback HTTP. Client timing includes
serialization, transport, queueing, computation and response; disk IO is excluded.
The following points use concurrency one:

| Backend | RTFx | Speedup vs FP32 | p50 ms |
|---|---:|---:|---:|
| PyTorch FP32 | 8.114 | 1.000x | 616.9 |
| PyTorch BF16 | 11.523 | 1.420x | 432.6 |
| TensorRT permissive hybrid | 10.764 | 1.327x | 463.7 |
| TensorRT strict BF16 hybrid | 11.175 | 1.377x | 446.8 |

The strict BF16 TensorRT candidate also reached **11.231 RTFx at C32**, with
14,124 ms p50 and 14,302 ms p99 queue-inclusive latency. Higher concurrency does
not imply lower single-request latency. Reported percentiles are medians of the
three trial percentiles, not percentiles pooled across all requests.

## Scheduler boost

The controlled follow-up changed only the maximum execution batch size/scheduler
for the same backend, precision, inputs, request count and concurrency:

| Backend at C32 | Max batch 8 RTFx | Batch 1 RTFx | Gain |
|---|---:|---:|---:|
| triton-hybrid-bf16-batch1-c32 | 9.810 | 10.801 | 10.1% |
| triton-torch-bf16-batch1-c32 | 10.443 | 11.575 | 10.8% |

Server counters confirm achieved mean batch one for the tuned points, versus
6.4 at C32 in the original dynamic batching configuration. The full before/after
counters and batch histograms are retained in `raw/results` and
`measured_summary.json`.

CUDA graphs helped the short 8 kHz, one-second explicit-export hybrid:
14.669 RTFx with graphs versus 8.407 without (strict FP32: 9.544 RTFx).
Both tested hybrid graph variants produced bitwise-equal outputs to their eager
counterparts on all 72 clips. A native BF16 graph control was not measured, so
this is a combined backend/graph result. Graphs remain disabled in serving.

## Precision and quality

The strict engines use enforced BF16 convolution tactics: 12/12 recognized
encoder and 28/28 decoder tactic entries across the profiles have BF16 IO.
FP32 normalization and audio transforms remain deliberate. The original Mamba
CUDA implementation remains in the hybrid; it is not a full TensorRT conversion.
The permissive and explicit-export controls widened most convolutions to FP32.
`engine_precision.json` and the full inspector reports expose the actual tactics.

Strict BF16 candidate-minus-eager-FP32 deltas across all 72 local clips:

- Mean PESQ delta: **-0.001316**; worst clip -0.010500.
- Mean STOI delta: **-0.00002734**; worst clip -0.00020623.
- Mean SI-SDR delta: **+0.005043 dB**.
- Minimum output SNR relative to eager FP32: **37.044 dB**.

All clips passed the provisional per-clip gates: output SNR ≥20 dB, STOI delta
≥−0.01 and PESQ delta ≥−0.05. These are engineering thresholds, not a production
quality approval. Clean-reference PESQ/STOI use a consistent 16 kHz evaluation.
FP16 eager autocast was rejected; the diagnostic input produced 8,000 nonfinite
samples out of 8,000 (`fp16_validation.json`).

The aggregate-fastest eager TensorRT candidate was the permissive
`bf16-explicit` at 7.386 RTFx across all local cases. Strict BF16 reached 7.252;
native BF16 reached 7.836. The supplied strict serving command explicitly chooses
`bf16-strict`; `selected_configuration.json` records the separate aggregate-speed
selection and is not evidence of an all-BF16 convolution engine.

## Scope and reproduction

The model revision is pinned, as are both container base-image digests. Model
files, built plans, paired input WAVs and saved output arrays have SHA256 evidence.
The dataset is four held-out English LibriSpeech test-clean speakers with seeded
white noise at 0/10 dB SNR. Source audio is 16 kHz: resampled 48 kHz cases do not
qualify native full-band quality. Multilingual, real noise, reverb, clipping,
packet loss, long-audio chunking and streaming were not evaluated.

`bash scripts/run_all.sh` composes the measured stages. This recorded execution
used staged scripts while resolving build/profile issues; a separate clean-room
one-command replay was not run. CPU CI checks conversion math, not GPU performance.
Engines must be rebuilt and requalified on a different target/runtime.

See `RESULTS.md` and `performance.csv` for all 82 aggregated performance rows;
`acceptance.json` for coverage; `raw/` for trials, hashes, quality and layer reports;
`gpu_telemetry.csv` for GPU telemetry including builds; `graph_parity.json` for
bitwise graph checks; and `runtime_bundle.json` for the local raw-artifact bundle.
The Git repository excludes model weights, engine binaries and audio; they can be
recreated using the scripts. The local handoff also retains the pinned checkpoint,
compiled engines, generated paired clips and saved enhanced waveforms.
