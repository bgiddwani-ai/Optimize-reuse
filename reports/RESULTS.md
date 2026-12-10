# Measured results

Hardware and runtime: see `environment.json`. Values below are medians across the recorded trials.
Local RTFx includes transfers and audio transforms; Triton RTFx includes HTTP and queueing. These scopes are reported separately.

| Configuration | Rate | Seconds | Batch | Concurrency | RTFx | p50 ms | p99 ms | Local FP32 speedup | Same-C Triton FP32 speedup | Observed mean batch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hybrid-bf16-eager | 8000 | 1.0 | 1 |  | 8.429 | 118.207 | 121.393 | 0.883x |  |  |
| hybrid-bf16-eager | 8000 | 5.0 | 1 |  | 20.093 | 248.987 | 252.288 | 1.183x |  |  |
| hybrid-bf16-eager | 8000 | 10.0 | 1 |  | 20.335 | 491.579 | 493.755 | 1.222x |  |  |
| hybrid-bf16-eager | 16000 | 1.0 | 1 |  | 7.575 | 131.963 | 134.753 | 1.119x |  |  |
| hybrid-bf16-eager | 16000 | 5.0 | 1 |  | 10.761 | 464.327 | 468.009 | 1.279x |  |  |
| hybrid-bf16-eager | 16000 | 10.0 | 1 |  | 10.900 | 917.393 | 920.688 | 1.377x |  |  |
| hybrid-bf16-eager | 48000 | 1.0 | 1 |  | 2.839 | 352.234 | 354.213 | 1.241x |  |  |
| hybrid-bf16-eager | 48000 | 5.0 | 1 |  | 3.886 | 1285.585 | 1292.212 | 1.461x |  |  |
| hybrid-bf16-eager | 48000 | 10.0 | 1 |  | 3.950 | 2532.201 | 2534.470 | 1.492x |  |  |
| hybrid-bf16-explicit-eager | 8000 | 1.0 | 1 |  | 8.407 | 118.513 | 120.194 | 0.881x |  |  |
| hybrid-bf16-explicit-eager | 8000 | 5.0 | 1 |  | 20.286 | 247.043 | 250.301 | 1.195x |  |  |
| hybrid-bf16-explicit-eager | 8000 | 10.0 | 1 |  | 20.342 | 490.988 | 494.897 | 1.223x |  |  |
| hybrid-bf16-explicit-eager | 16000 | 1.0 | 1 |  | 7.587 | 129.662 | 137.283 | 1.121x |  |  |
| hybrid-bf16-explicit-eager | 16000 | 5.0 | 1 |  | 10.804 | 462.609 | 465.539 | 1.284x |  |  |
| hybrid-bf16-explicit-eager | 16000 | 10.0 | 1 |  | 10.952 | 913.781 | 915.732 | 1.384x |  |  |
| hybrid-bf16-explicit-eager | 48000 | 1.0 | 1 |  | 2.858 | 349.958 | 351.698 | 1.249x |  |  |
| hybrid-bf16-explicit-eager | 48000 | 5.0 | 1 |  | 3.906 | 1280.469 | 1288.037 | 1.469x |  |  |
| hybrid-bf16-explicit-eager | 48000 | 10.0 | 1 |  | 3.982 | 2510.428 | 2520.418 | 1.504x |  |  |
| hybrid-bf16-explicit-graph | 8000 | 1.0 | 1 |  | 14.669 | 68.413 | 69.132 | 1.537x |  |  |
| hybrid-bf16-explicit-graph | 8000 | 5.0 | 1 |  | 20.705 | 241.307 | 245.040 | 1.220x |  |  |
| hybrid-bf16-explicit-graph | 8000 | 10.0 | 1 |  | 20.475 | 488.172 | 491.048 | 1.231x |  |  |
| hybrid-bf16-explicit-graph | 16000 | 1.0 | 1 |  | 7.700 | 129.606 | 132.312 | 1.137x |  |  |
| hybrid-bf16-explicit-graph | 16000 | 5.0 | 1 |  | 10.819 | 461.980 | 465.734 | 1.286x |  |  |
| hybrid-bf16-explicit-graph | 16000 | 10.0 | 1 |  | 10.973 | 910.998 | 913.260 | 1.387x |  |  |
| hybrid-bf16-explicit-graph | 48000 | 1.0 | 1 |  | 2.870 | 348.365 | 350.396 | 1.255x |  |  |
| hybrid-bf16-explicit-graph | 48000 | 5.0 | 1 |  | 3.917 | 1276.756 | 1283.651 | 1.473x |  |  |
| hybrid-bf16-explicit-graph | 48000 | 10.0 | 1 |  | 3.991 | 2506.756 | 2511.699 | 1.507x |  |  |
| hybrid-bf16-graph | 8000 | 1.0 | 1 |  | 14.668 | 68.126 | 69.509 | 1.537x |  |  |
| hybrid-bf16-graph | 8000 | 5.0 | 1 |  | 20.680 | 242.292 | 245.621 | 1.218x |  |  |
| hybrid-bf16-graph | 8000 | 10.0 | 1 |  | 20.354 | 491.530 | 493.750 | 1.224x |  |  |
| hybrid-bf16-graph | 16000 | 1.0 | 1 |  | 7.677 | 130.145 | 132.550 | 1.134x |  |  |
| hybrid-bf16-graph | 16000 | 5.0 | 1 |  | 10.737 | 465.335 | 469.050 | 1.276x |  |  |
| hybrid-bf16-graph | 16000 | 10.0 | 1 |  | 10.925 | 915.321 | 917.158 | 1.381x |  |  |
| hybrid-bf16-graph | 48000 | 1.0 | 1 |  | 2.858 | 350.414 | 352.625 | 1.249x |  |  |
| hybrid-bf16-graph | 48000 | 5.0 | 1 |  | 3.861 | 1296.767 | 1300.196 | 1.452x |  |  |
| hybrid-bf16-graph | 48000 | 10.0 | 1 |  | 3.944 | 2533.751 | 2543.584 | 1.490x |  |  |
| reference | 8000 | 1.0 | 1 |  | 9.544 | 102.878 | 114.422 | 1.000x |  |  |
| reference | 8000 | 5.0 | 1 |  | 16.978 | 294.094 | 296.466 | 1.000x |  |  |
| reference | 8000 | 10.0 | 1 |  | 16.636 | 601.213 | 608.212 | 1.000x |  |  |
| reference | 16000 | 1.0 | 1 |  | 6.770 | 147.390 | 151.724 | 1.000x |  |  |
| reference | 16000 | 5.0 | 1 |  | 8.416 | 596.242 | 604.656 | 1.000x |  |  |
| reference | 16000 | 10.0 | 1 |  | 7.913 | 1261.425 | 1284.463 | 1.000x |  |  |
| reference | 48000 | 1.0 | 1 |  | 2.287 | 436.903 | 441.053 | 1.000x |  |  |
| reference | 48000 | 5.0 | 1 |  | 2.659 | 1865.032 | 1912.929 | 1.000x |  |  |
| reference | 48000 | 10.0 | 1 |  | 2.648 | 3797.875 | 3813.266 | 1.000x |  |  |
| torch-bf16 | 8000 | 1.0 | 1 |  | 7.897 | 121.996 | 139.865 | 0.827x |  |  |
| torch-bf16 | 8000 | 5.0 | 1 |  | 22.345 | 223.579 | 227.577 | 1.316x |  |  |
| torch-bf16 | 8000 | 10.0 | 1 |  | 21.989 | 455.437 | 457.092 | 1.322x |  |  |
| torch-bf16 | 16000 | 1.0 | 1 |  | 8.038 | 122.728 | 132.916 | 1.187x |  |  |
| torch-bf16 | 16000 | 5.0 | 1 |  | 11.447 | 436.765 | 440.796 | 1.360x |  |  |
| torch-bf16 | 16000 | 10.0 | 1 |  | 11.608 | 861.109 | 863.907 | 1.467x |  |  |
| torch-bf16 | 48000 | 1.0 | 1 |  | 3.049 | 327.495 | 330.946 | 1.333x |  |  |
| torch-bf16 | 48000 | 5.0 | 1 |  | 4.171 | 1198.781 | 1201.810 | 1.568x |  |  |
| torch-bf16 | 48000 | 10.0 | 1 |  | 4.217 | 2372.690 | 2379.325 | 1.593x |  |  |

Quality deltas are candidate minus eager FP32. Gates are provisional engineering thresholds.

| Candidate | Clips | Failed clips | Min output SNR dB | Mean STOI delta | Mean PESQ delta |
|---|---:|---:|---:|---:|---:|
| quality-bf16-eager | 72 | 0 | 37.294 | -0.000035 | -0.001486 |
| quality-bf16-explicit-eager | 72 | 0 | 36.014 | -0.000034 | -0.001590 |
| quality-bf16-explicit-graph | 72 | 0 | 36.014 | -0.000034 | -0.001590 |
| quality-bf16-graph | 72 | 0 | 37.294 | -0.000035 | -0.001486 |
| quality-torch-bf16 | 72 | 0 | 42.723 | -0.000007 | 0.000682 |
