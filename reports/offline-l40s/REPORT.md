# RE-USE offline qualification on NVIDIA L40S — 2026-12-11

Use native BF16 eager inference for varied-length offline clips. Graph capture is useful for large buckets of repeated exact shapes; it is a poor default when shapes rarely repeat. TensorRT CNN offload did not beat the native BF16 candidates in this experiment.

## Repeated exact-shape throughput

The table reports the highest measured median among quality-passing BF16 candidates. All comparisons use this L40S, the same inputs and three trials. The eager comparator is the best measured BF16 batch setting, including the autotuning controls. FP32 uses batch one with TF32 disabled.

| Clip | Fastest tested BF16 configuration | Batch | RTFx | vs best eager BF16 | vs FP32 B1 |
|---:|---|---:|---:|---:|---:|
| 1 s | torch-bf16-audio-fused-tuned-b2 | 2 | 33.092 | 1.040x | 1.276x |
| 5 s | torch-bf16-audio-tuned-b1 | 1 | 46.988 | 1.046x | 1.522x |
| 10 s | torch-bf16-audio-tuned-b1 | 1 | 46.447 | 1.030x | 1.575x |

The one-second fused-join peak is only about 0.5% above the simpler tuned audio graph (32.916 RTFx). Fusion regressed longer cases and is optional. The combined fixed-shape gain over the best eager BF16 controls is about 3–5%; comparing only with eager batch one would overstate its offline benefit. Full-audio graphs alone improve one-second batch-one throughput from 21.896 RTFx to 31.327 RTFx; the measured JSON contains unrounded values.

![Measured batch curves](performance.png)

Steady-state timing includes pinned H2D, STFT, the model, artifact suppression, synthesis, pinned D2H, host scheduling and the final synchronization. It excludes file IO, model loading, pinning, warmup, capture, validation and output export. Each duration uses eight unique paired clips repeated four times for 32 load clips per trial. Repetition does not expand the quality set. Batch sizes are actual executed sizes, not requested labels on smaller tails.

## Distinct-length jobs

This separate test uses 24 distinct sample counts spanning 1–10 seconds (132.004 seconds of audio). Each input is processed once. Timers start after Python imports and include model setup, input validation/IO, pinning, inference, any warmup/capture, and FLOAT WAV/NumPy exports. Interpreter/import startup and the last metadata write are outside this timer. This is one measured job per mode on cached local input files, not a three-trial steady-state throughput claim.

| Job | Seconds | RTFx | Graph captures |
|---|---:|---:|---:|
| bf16-eager | 6.351 | 20.786 | 0 |
| bf16-fused-audio | 23.469 | 5.625 | 24 |
| bf16-fused-eager | 10.943 | 12.063 | 0 |
| reference | 7.958 | 16.587 | 0 |

![Measured distinct-length job throughput](variable_jobs.png)

Eager BF16 is the useful default here. Forced audio graphs capture all 24 shapes and take much longer. Fusion also incurs kernel setup and offers no useful job-level improvement in this check. The supplied production invocation uses `--graph none --warmup 0 --trials 1` to avoid three warmup forwards for every unique shape.

## Quality and evidence

The audit covers 52 reported configurations, 12,192 measured clip responses, 7,815 measured batch/HTTP calls, 928 passing paired configuration/clip quality checks, and 976 verified saved waveform hashes. Two batch-32 graph configurations retain qualified one-/five-second buckets and reject ten seconds with CUDA OOM. A batch-32 TensorRT build exceeded the 4 GiB workspace cap; the final profile supports batches one/two at 16 kHz for 1–10 seconds. These rejections remain in the raw logs and command histories.

The immutable model snapshot has 21 verified file hashes; both L40S engine hashes match their build metadata. The separate Triton join math check passes bitwise for 24 dtype/shape/layout cases. All model comparisons retain FP32 normalization/audio transforms and use signed candidate-minus-eager-FP32 metrics. Gates are output SNR ≥20 dB, STOI delta ≥−0.01 and PESQ delta ≥−0.05. SI-SDR is reported separately. Selection-specific signed deltas and worst cases are in `selection.json`.

The fixed quality set contains four held-out LibriSpeech speakers, two AWGN levels, and three durations at 16 kHz: 24 inputs. The varied-length set crops the existing eight ten-second pairs and does not add independent speakers/noise conditions. This is an English synthetic-noise conversion check, not broad production-quality certification.

## Bottleneck and runtime

The one-second full-audio graph profile attributes about 69% of CUDA kernel time to native Mamba selective scan and causal convolution. Those kernels remain outside the TensorRT CNN subgraphs. The custom Triton join fuses residual additions, backward reversal and concatenation; it does not replace the scans. Detailed kernel names and shares are in `kernel_breakdown.json`; profiler timings are diagnostic, not benchmark timings.

Runtime: one NVIDIA L40S (46,068 MiB reported by nvidia-smi), 350 W power cap, eight CPU cores, PyTorch 25.03 / CUDA 12.8, TensorRT 10.9.0.34, Triton Server 25.03, mamba-ssm 2.2.5 and causal-conv1d 1.5.2. Kernel driver 565.57.01 uses the container's CUDA forward-compatibility driver 570.124.06. TF32 is disabled throughout; cuDNN autotuning is enabled only for explicitly named tuned cases. No concurrent GPU workload was present during measurements.

See [reproduction instructions](../../docs/OFFLINE.md), [HTTP results](SERVING.md), [full performance CSV](performance.csv), [acceptance audit](acceptance.json), and [actual TensorRT precision](engine_precision.json). Raw metadata, requests, quality rows, logs, source hashes and telemetry are included under `raw/`. Large output arrays, engine binaries and full Chrome traces remain in the checksummed runtime archive under `artifacts/`.
