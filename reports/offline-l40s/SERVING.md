# L40S Triton HTTP controls

Each point uses batch-one dispatch, 64 requests per trial and three trials. `d1`/`d5` identify seconds; `c1`/`c32` identify concurrency. Latency includes HTTP serialization, queueing, inference and response. All 16 points pass paired quality checks.

| Configuration | RTFx | p50 ms | p99 ms |
|---|---:|---:|---:|
| bf16-audio-d1-c1 | 30.283 | 32.95 | 33.51 |
| bf16-audio-d1-c32 | 30.614 | 1028.69 | 1044.77 |
| bf16-audio-d5-c1 | 44.856 | 111.44 | 113.54 |
| bf16-audio-d5-c32 | 45.179 | 3513.09 | 3547.68 |
| bf16-d1-c1 | 20.074 | 49.38 | 52.55 |
| bf16-d1-c32 | 20.068 | 1555.21 | 1606.04 |
| bf16-d5-c1 | 44.017 | 113.56 | 114.83 |
| bf16-d5-c32 | 44.307 | 3578.06 | 3617.68 |
| fp32-d1-c1 | 24.748 | 40.07 | 42.75 |
| fp32-d1-c32 | 24.819 | 1263.51 | 1280.95 |
| fp32-d5-c1 | 29.407 | 169.88 | 171.99 |
| fp32-d5-c32 | 29.426 | 5407.45 | 5440.66 |
| hybrid-audio-d1-c1 | 29.959 | 33.31 | 33.86 |
| hybrid-audio-d1-c32 | 30.340 | 1037.68 | 1054.17 |
| hybrid-audio-d5-c1 | 43.741 | 114.35 | 116.42 |
| hybrid-audio-d5-c32 | 43.551 | 3639.64 | 3682.37 |
