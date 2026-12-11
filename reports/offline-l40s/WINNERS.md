# Measured offline winners

| Seconds | Configuration | Actual batch | Median RTFx | vs best eager BF16 | vs FP32 B1 |
|---:|---|---:|---:|---:|---:|
| 1 | torch-bf16-audio-fused-tuned-b2 | 2 | 33.092 | 1.040x | 1.276x |
| 5 | torch-bf16-audio-tuned-b1 | 1 | 46.988 | 1.046x | 1.522x |
| 10 | torch-bf16-audio-tuned-b1 | 1 | 46.447 | 1.030x | 1.575x |
