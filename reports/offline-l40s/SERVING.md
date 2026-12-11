# L40S Triton HTTP: base versus performant

Base: native FP32 eager. Performant: native BF16 with full-audio CUDA graphs. Both use batch-one dispatch, without cuDNN autotuning or the fused join. These are serving settings, separate from the offline policy.

Each point is the median of three trials with 64 requests per trial. Latency includes HTTP serialization, queueing, inference and response. Both concurrency levels execute actual batches of one. All eight points pass paired quality gates.

| Clip | Concurrency | Base RTFx | Performant RTFx | Speedup | Base / performant p50 ms |
|---:|---:|---:|---:|---:|---:|
| 1 s | 1 | 24.748 | 30.283 | 1.224x | 40.07 / 32.95 |
| 1 s | 32 | 24.819 | 30.614 | 1.233x | 1263.51 / 1028.69 |
| 5 s | 1 | 29.407 | 44.856 | 1.525x | 169.88 / 111.44 |
| 5 s | 32 | 29.426 | 45.179 | 1.535x | 5407.45 / 3513.09 |

See [raw serving records](raw/serving) for each trial, p99, request hashes, output hashes and Triton execution statistics.
